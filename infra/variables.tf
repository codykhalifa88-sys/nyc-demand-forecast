variable "project" {
  type        = string
  default     = "nyc-demand"
  description = "Tag applied to every resource; the teardown sweep keys off it."
}

variable "aws_region" {
  type    = string
  default = "us-east-1"
}

variable "moto_endpoint" {
  type        = string
  default     = ""
  description = "Local emulator endpoint. Empty means real AWS."
}

variable "enable_budgets" {
  type        = bool
  default     = false
  description = <<-EOT
    Budgets require a resolvable account ID, which the moto provider config
    deliberately skips. Off locally, ON for real AWS -- where it is applied
    first, alone, before any resource that can cost money.
  EOT
}

variable "enable_lambda" {
  type        = bool
  default     = false
  description = <<-EOT
    Lambda metadata applies fine against moto, but moto cannot EXECUTE the
    code (its no-Docker backend echoes the request body rather than running
    anything). The local path invokes the handler directly through
    serving/local_server.py instead, so the function is not created locally.
  EOT
}

variable "log_retention_days" {
  type    = number
  default = 7
}
