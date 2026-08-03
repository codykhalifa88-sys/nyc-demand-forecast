resource "aws_apigatewayv2_api" "http" {
  name          = "${var.project}-api"
  protocol_type = "HTTP"
  description   = "Forecast endpoint. HTTP API rather than REST: ~1/3.5 the cost for features not needed here."
  tags          = local.tags
}

resource "aws_apigatewayv2_stage" "default" {
  api_id      = aws_apigatewayv2_api.http.id
  name        = "$default"
  auto_deploy = true

  # Throttled because this is a demo endpoint with public credentials-free
  # access. An unthrottled Lambda behind a public URL is how a $5 budget
  # becomes a $500 one.
  default_route_settings {
    throttling_burst_limit = 20
    throttling_rate_limit  = 10
  }

  tags = local.tags
}
