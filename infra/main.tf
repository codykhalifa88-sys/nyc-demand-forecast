terraform {
  required_version = ">= 1.5"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

locals {
  using_moto = var.moto_endpoint != ""

  # Applied to everything, so teardown can sweep by tag independently of
  # Terraform state. That matters because Lambda creates its CloudWatch log
  # group implicitly on first invocation; that group is NOT in state, survives
  # `terraform destroy`, and accrues storage charges indefinitely. It is
  # declared explicitly in cloudwatch.tf for exactly this reason.
  tags = {
    Project    = var.project
    AutoDelete = "true"
    ManagedBy  = "terraform"
  }
}

# When using_moto, every endpoint is redirected at the local emulator.
#
# s3_use_path_style is required: without it the provider builds
# virtual-hosted-style URLs (bucket.s3.region.amazonaws.com) which do not
# resolve to localhost. Found by actually running it, in a sibling project and
# again here.
#
# skip_requesting_account_id has a consequence worth knowing: the provider then
# has no account ID, and aws_budgets_budget builds its resource ID as
# "AccountID:BudgetName". Against moto that yields ":name" and the apply fails.
# Budgets are therefore gated off locally -- see guardrails.tf. They are applied
# FIRST against real AWS, which is the path that matters for cost safety.
provider "aws" {
  region                      = var.aws_region
  access_key                  = local.using_moto ? "test" : null
  secret_key                  = local.using_moto ? "test" : null
  s3_use_path_style           = local.using_moto
  skip_credentials_validation = local.using_moto
  skip_metadata_api_check     = local.using_moto
  skip_requesting_account_id  = local.using_moto

  dynamic "endpoints" {
    for_each = local.using_moto ? [1] : []
    content {
      s3           = var.moto_endpoint
      dynamodb     = var.moto_endpoint
      lambda       = var.moto_endpoint
      iam          = var.moto_endpoint
      sts          = var.moto_endpoint
      logs         = var.moto_endpoint
      cloudwatch   = var.moto_endpoint
      apigatewayv2 = var.moto_endpoint
      sns          = var.moto_endpoint
      budgets      = var.moto_endpoint
    }
  }
}
