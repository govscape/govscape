# GovScape hosting (OpenTofu)

This directory manages the GovScape website on AWS with [OpenTofu](https://opentofu.org) (>= 1.10).
All data (page images, indices, PDFs) is served from source.coop; AWS only hosts the site and the API.

```
viewer ──HTTPS──► CloudFront (site_domains, ACM cert, WAF)
                    ├─ default  ──► S3 bucket (SvelteKit static build, private via OAC)
                    │               + spa_rewrite function: extension-less paths → /index.html,
                    │                 www → bare domain
                    └─ /api/*   ──► Elastic IP public DNS name:8080 (HTTP) ──► EC2 instance
                                     Docker: ghcr.io/govscape/govscape, run_gunicorn
                                     indices synced anonymously from source.coop on start
                                     to a data volume (EBS) that outlives the instance
browser ──► data.source.coop/govscape/eota-derivative-data/<serving dir>/img  (page images)
        ──► data.source.coop/govscape/eota-pdf-archive/pdfs                    (PDF downloads)
```

The stack serves `govscape.net`, `www.govscape.net` (redirected to `govscape.net`) and `next.govscape.net` (see `terraform.tfvars`). The old govscape.net site was built by hand and is not managed here. See [Cutover](#cutover-to-govscapenet).

| File | Contents |
| --- | --- |
| `bootstrap/` | S3 bucket for this stack's state (applied once, keeps its own local state) |
| `main.tf` | OpenTofu and provider versions, state backend, AWS providers, `govscape.net` zone lookup |
| `network.tf` | VPC, one public subnet, internet gateway |
| `api.tf` | API instance, Elastic IP, security group (CloudFront origin-facing IPs only), SSM role |
| `frontend.tf` | Site bucket, CloudFront distribution and SPA function, ACM certificate, DNS aliases |
| `github.tf` | GitHub Actions OIDC provider and the frontend deploy role |
| `templates/cloud-init.yaml.tftpl` | Instance bootstrap: Docker + `govscape-api` systemd service |

## Prerequisites

- OpenTofu >= 1.10 and the AWS CLI, with credentials for the AWS account that holds the `govscape.net` Route 53 zone.
- The `ghcr.io/govscape/govscape` package must be public, so the instance can pull it without credentials (GitHub → package settings → visibility). It is published by `.github/workflows/publish-app-image.yml`.
- A populated serving directory on source.coop (`serving_data_dir`, default `prod-serving`). Generate one with `scripts/generate_serving_data.sh`.

## First-time setup

```bash
# 1. State bucket (once per account). If the name is taken, pick another and
#    pass it to `tofu init -backend-config=bucket=<name>` below.
cd infra/bootstrap
tofu init && tofu apply

# 2. The site stack
cd ..
tofu init
tofu plan -out=site.tfplan     # review
tofu apply site.tfplan
```

If the account already has a GitHub Actions OIDC provider, `apply` fails with `EntityAlreadyExists`. Set `create_github_oidc_provider = false` in `terraform.tfvars` and apply again.

3. Set the deploy workflow's repository variables from the outputs:

```bash
gh variable set AWS_SITE_DEPLOY_ROLE_ARN --body "$(tofu output -raw site_deploy_role_arn)"
gh variable set SITE_BUCKET              --body "$(tofu output -raw site_bucket)"
gh variable set SITE_DISTRIBUTION_ID     --body "$(tofu output -raw site_distribution_id)"
```

4. Run the **Deploy Site** workflow from `main` (Actions → Deploy Site → Run workflow, or `gh workflow run deploy-site.yml --ref main`).

## Deploying

- **Frontend:** run `deploy-site.yml` by hand from `main` (`gh workflow run deploy-site.yml --ref main`); it doesn't run on pushes. It builds `interface/`, syncs the build to the site bucket and invalidates `/index.html`. The deploy role only trusts `main`, so runs from other branches fail to get AWS credentials.
- **API:** `publish-app-image.yml` publishes `ghcr.io/govscape/govscape:sha-<short sha>` (and `:main`) on every push to `main`. To deploy, set `app_image` in `terraform.tfvars` to the new `sha-` tag and run `tofu apply`. This replaces the instance, so expect a few minutes of API downtime while the new one pulls the image and loads the models. The data volume, with the indices, moves to the new instance. Changing other server settings (`serving_data_dir`, `server_args`, gunicorn settings) works the same way.
- **New data:** after regenerating the serving directory, restart the service (below). On every start, the service downloads the index files that are missing or have changed (by size and modification time). It doesn't delete files that are gone from the serving directory, such as a rebuilt keyword index's old segments: to free their space, stop the service, delete that index's directory under `/data/<serving_data_dir>/` and start it again.

## Operating the instance

There is no SSH; use SSM Session Manager (requires the [Session Manager plugin](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html)):

```bash
aws ssm start-session --region us-west-2 --target "$(tofu output -raw api_instance_id)"
sudo journalctl -u govscape-api -f       # logs
sudo systemctl restart govscape-api      # re-pull the image tag and any changed indices
```

Health check: `curl https://next.govscape.net/api/health/`.

Security note: traffic between CloudFront and the instance is plain HTTP. The security group only allows CloudFront's origin-facing IP ranges, and the API serves only public data.

## Sizing

The downloaded indices and the model cache live in `/data`, on a `gp3a` EBS volume (`awscc_ec2_volume.data`) that is separate from the instance: stopping or replacing the instance keeps it, and `tofu destroy` deletes it. `gp3a` bills for the data stored rather than the volume's size, plus all of the provisioned IOPS and throughput. The volume is therefore sized with room for an updated index file to be downloaded next to the one it replaces (`data_volume_gb`). It's created with the `awscc` provider because the `aws` provider rejects `gp3a` with provisioned IOPS.

The full archive (~1.2B pages) has an estimated 6 TB of indices: about 2.6 TB for `index/`, 1.9 TB for `index_img_pg/`, 1.2-1.4 TB for `index_keyword/` and 0.1 TB for `index_metadata/`. The first start downloads all of it, which takes several hours: the instance's sustained EBS throughput is the limit (~310 MB/s for `r7i.2xlarge`, with short bursts above that).

The vector indices are served from disk (`--vector_index_type Disk`), so they must be the IVF-PQ indices that `infra/index` builds; `Memory` would need over 550 GB of RAM at this scale. RAM holds the coarse centroids (~1 GB) and the text and visual models, which run on the CPU, and caches what is read from the volume. If searches are slow, compare the volume's read throughput and IOPS in CloudWatch with `data_volume_throughput` and `data_volume_iops`, and with the instance type's own EBS limits, before raising them. Then tune `gunicorn_workers`.

## Cutover to govscape.net

Do this once the full serving directory exists and the stack has been checked on next.govscape.net. The certificate already covers `govscape.net` and `*.govscape.net`, so the names can move between the distributions without a gap.

1. Move both names from the old distribution to this one. CloudFront then sends their requests here, even before DNS changes:

   ```bash
   target="$(tofu output -raw site_distribution_id)"
   for domain in govscape.net www.govscape.net; do
     etag="$(aws cloudfront get-distribution --id "$target" --query ETag --output text)"
     aws cloudfront update-domain-association --domain "$domain" \
       --target-resource "DistributionId=$target" --if-match "$etag"
   done
   ```

2. In `terraform.tfvars`, set `site_domains = ["govscape.net", "www.govscape.net", "next.govscape.net"]`. Add `import` blocks for the existing apex and `www` A records, so they are adopted rather than duplicated:

   ```hcl
   import {
     to = aws_route53_record.site["govscape.net-A"]
     id = "<zone id>_govscape.net_A"
   }
   ```

   Run `tofu plan`, check that it only changes DNS records, then `tofu apply`.
3. Check the site. To roll back, run step 1 with the old distribution's ID as `target`, and point the A records back at it. This needs the old stack to still be running.
4. Once the old stack is no longer needed as a fallback, retire `.github/workflows/deploy-frontend.yml` (it deploys the old site from the `prod-serving` branch) and delete the old stack by hand: the old distribution, the `govscape-frontend-prod` bucket, the old EC2 instance with its Auto Scaling group, load balancer and certificates, and the deploy IAM user whose keys are in the `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY` repository secrets. Keep the `CreatedByCloudFront-0f386cee` web ACL and the `govscape.net` certificate validation record, which this stack uses. Archive and retire `bcgl-public-bucket` once nothing reads from it.
