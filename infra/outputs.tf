output "artifacts_bucket" {
  value = aws_s3_bucket.artifacts.id
}

output "feature_table" {
  value = aws_dynamodb_table.features.name
}

output "prediction_table" {
  value = aws_dynamodb_table.predictions.name
}

output "api_endpoint" {
  value       = aws_apigatewayv2_api.http.api_endpoint
  description = "Base URL. Against moto this is synthetic -- the local path serves via uvicorn."
}

output "log_group" {
  value = aws_cloudwatch_log_group.lambda.name
}
