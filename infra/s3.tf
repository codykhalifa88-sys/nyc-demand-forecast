# force_destroy so teardown does not strand a bucket that still holds model
# artifacts. Without it `terraform destroy` fails on a non-empty bucket and
# leaves everything else half-removed.
resource "aws_s3_bucket" "artifacts" {
  bucket        = "${var.project}-artifacts"
  force_destroy = true
  tags          = local.tags
}

resource "aws_s3_bucket_public_access_block" "artifacts" {
  bucket                  = aws_s3_bucket.artifacts.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_versioning" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id
  versioning_configuration {
    status = "Enabled"
  }
}
