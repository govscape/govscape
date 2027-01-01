environment  = "next"
site_domains = ["govscape.net", "www.govscape.net", "next.govscape.net"]

# Pin to an immutable tag from the publish-app-image workflow (sha-<short sha>);
# applying a new tag replaces the API instance.
app_image = "ghcr.io/govscape/govscape:sha-93552ae"

# The full archive, embedded with Qwen3 (text) and SigLIP 2 (images); queries must
# be embedded with the same models. Its vector indices are disk-based (infra/index).
serving_data_dir = "prod-serving"
server_args      = "--text_model Qwen3 --visual_model SigLIP --keyword_index_type Tantivy --vector_index_type Disk"
instance_type    = "r7i.2xlarge"
