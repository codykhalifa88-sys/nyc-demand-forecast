# Applied FIRST and ALONE against real AWS, before anything that can cost money:
#
#   terraform apply -target=aws_budgets_budget.monthly \
#                   -target=aws_sns_topic.alerts
#
# then STOP and confirm the SNS subscription by email. An unconfirmed
# subscription is the single most common way a budget alarm silently does
# nothing -- the budget exists, the console looks right, and no notification is
# ever delivered.
#
# Gated off for moto: the local provider config skips account-ID resolution, so
# the budget's "AccountID:BudgetName" resource ID cannot be constructed.
resource "aws_budgets_budget" "monthly" {
  count = var.enable_budgets ? 1 : 0

  name         = "${var.project}-monthly"
  budget_type  = "COST"
  limit_amount = "5.0"
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  # Both ACTUAL and FORECASTED. Actual-only tells you after the money is gone.
  notification {
    comparison_operator       = "GREATER_THAN"
    threshold                 = 50
    threshold_type            = "PERCENTAGE"
    notification_type         = "ACTUAL"
    subscriber_sns_topic_arns = [aws_sns_topic.alerts.arn]
  }

  notification {
    comparison_operator       = "GREATER_THAN"
    threshold                 = 80
    threshold_type            = "PERCENTAGE"
    notification_type         = "FORECASTED"
    subscriber_sns_topic_arns = [aws_sns_topic.alerts.arn]
  }

  notification {
    comparison_operator       = "GREATER_THAN"
    threshold                 = 100
    threshold_type            = "PERCENTAGE"
    notification_type         = "ACTUAL"
    subscriber_sns_topic_arns = [aws_sns_topic.alerts.arn]
  }
}
