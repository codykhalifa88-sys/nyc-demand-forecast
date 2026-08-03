# Declared EXPLICITLY rather than letting Lambda create it implicitly.
#
# This is the single most important resource in this file for cost safety. A
# Lambda-created log group is not in Terraform state, so `terraform destroy`
# leaves it behind, with default retention of "never expire", accruing storage
# charges forever. Declaring it here makes it destroyable and caps retention.
resource "aws_cloudwatch_log_group" "lambda" {
  name              = "/aws/lambda/${var.project}-forecast"
  retention_in_days = var.log_retention_days
  tags              = local.tags
}

resource "aws_sns_topic" "alerts" {
  name = "${var.project}-alerts"
  tags = local.tags
}

# Fires when the model stops beating seasonal naive. MASE >= 1.0 means the
# baseline would now be a better forecaster, which is the operationally
# meaningful threshold rather than an arbitrary error level.
resource "aws_cloudwatch_metric_alarm" "forecast_mase" {
  alarm_name          = "${var.project}-mase-above-naive"
  comparison_operator = "GreaterThanOrEqualToThreshold"
  evaluation_periods  = 1
  metric_name         = "ForecastMASE"
  namespace           = "NycDemand"
  period              = 3600
  statistic           = "Average"
  threshold           = 1.0
  alarm_description   = "Model is no longer beating seasonal_naive_168."
  alarm_actions       = [aws_sns_topic.alerts.arn]
  treat_missing_data  = "notBreaching"
  tags                = local.tags
}

resource "aws_cloudwatch_metric_alarm" "feature_drift" {
  alarm_name          = "${var.project}-feature-drift"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 1
  metric_name         = "MaxFeaturePSI"
  namespace           = "NycDemand"
  period              = 3600
  statistic           = "Maximum"
  threshold           = 0.25 # the conventional PSI "significant shift" line
  alarm_description   = "A feature distribution has shifted significantly."
  alarm_actions       = [aws_sns_topic.alerts.arn]
  treat_missing_data  = "notBreaching"
  tags                = local.tags
}
