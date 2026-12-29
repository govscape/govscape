# The prod-serving builds. Changing a running builder's image or instance type
# replaces it or interrupts it, so apply with this file while they run.
remote_data_dir = "prod-serving/"

# The keyword and metadata indexes are built, and their builders have been removed.
indexes = ["txt", "img_pg"]

app_image = "ghcr.io/govscape/govscape:sha-95aa418"
app_images = {
  keyword  = "ghcr.io/govscape/govscape:sha-8584513"
  metadata = "ghcr.io/govscape/govscape:sha-8584513"
}

# There was no spot capacity for the default g6.8xlarge.
vector_instance_type = "g4dn.8xlarge"

# Spot interruptions came more often than the vector builders' saves, so they were
# moved to on-demand instances, with their root volumes.
use_spot = false

instance_types = { keyword = "m7i.4xlarge" }
