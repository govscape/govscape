environment  = "next"
site_domains = ["next.govscape.net"]

# Pin to an immutable tag from the publish-app-image workflow (sha-<short sha>);
# applying a new tag replaces the API instance. Before applying the settings below,
# set this to a build that skips indices already on the data volume; older ones
# download them again on every start.
app_image = "ghcr.io/govscape/govscape:sha-d4c6b92"

# The full archive, embedded with Qwen3 (text) and SigLIP 2 (images); queries must
# be embedded with the same models. Its vector indices are disk-based (infra/index).
serving_data_dir = "prod-serving"
server_args      = "--text_model Qwen3 --visual_model SigLIP --keyword_index_type Tantivy --vector_index_type Disk"
instance_type    = "r7i.2xlarge"
