variable "environment" {
  description = "Short name used to prefix resource names, e.g. \"next\""
  type        = string
}

variable "site_domains" {
  description = "Hostnames in the govscape.net zone served by CloudFront; the first one is the primary name"
  type        = list(string)

  validation {
    condition     = length(var.site_domains) > 0
    error_message = "site_domains must contain at least one hostname."
  }
}

variable "app_image" {
  description = "Docker image of the API server; prefer an immutable sha-* tag. Changing it replaces the instance."
  type        = string
}

variable "instance_type" {
  description = "x86_64 Nitro instance type. RAM holds the embedding models and the vector indices' coarse centroids, and caches what is read from the data volume"
  type        = string
  default     = "r7i.2xlarge"
}

variable "root_volume_gb" {
  description = "Root volume size, which holds the OS and the Docker image (data lives on the data volume)"
  type        = number
  default     = 60
}

variable "data_volume_gb" {
  description = "Data volume size in GiB; gp3a bills only for what is stored. It must fit the serving directory's indices (~6 TB for 1.2B pages) plus a second copy of the largest file (~2.5 TB), for when it's updated"
  type        = number
  default     = 10240
}

variable "data_volume_iops" {
  description = "Data volume IOPS; reranking vector search results reads ~1,000 vectors per query at random"
  type        = number
  default     = 12000
}

variable "data_volume_throughput" {
  description = "Data volume throughput in MiB/s; a vector search over 1.2B pages reads ~85 MB of inverted lists"
  type        = number
  default     = 500
}

variable "serving_data_dir" {
  description = "Serving directory in the source.coop derivative repository, e.g. prod-serving"
  type        = string
  default     = "prod-serving"
}

variable "server_args" {
  description = "Model and index arguments passed to scripts.serving.run_gunicorn"
  type        = string
  default     = "--text_model Qwen3 --visual_model SigLIP --keyword_index_type Tantivy --vector_index_type Disk"
}

variable "gunicorn_workers" {
  type    = number
  default = 4
}

variable "create_github_oidc_provider" {
  description = "Create the account-wide GitHub Actions OIDC provider; set false if the account already has one"
  type        = bool
  default     = true
}
