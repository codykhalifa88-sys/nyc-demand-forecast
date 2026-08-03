# Feature vectors, keyed (zone_id#horizon, as_of). The range key is an ISO
# timestamp string so a descending query with Limit=1 returns the newest
# materialised vector in one point read -- which is all the serving path does.
#
# PAY_PER_REQUEST rather than provisioned: traffic here is a demo, and
# provisioned capacity bills whether or not anything calls it.
resource "aws_dynamodb_table" "features" {
  name         = "${var.project}-features"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "zone_id"
  range_key    = "as_of"

  attribute {
    name = "zone_id"
    type = "S"
  }

  attribute {
    name = "as_of"
    type = "S"
  }

  tags = local.tags
}

resource "aws_dynamodb_table" "predictions" {
  name         = "${var.project}-predictions"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "zone_id"
  range_key    = "target_hour"

  attribute {
    name = "zone_id"
    type = "S"
  }

  attribute {
    name = "target_hour"
    type = "S"
  }

  tags = local.tags
}
