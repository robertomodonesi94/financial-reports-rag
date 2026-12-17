# Same infrastructure as deploy/bootstrap.yaml (CloudFormation), written in Terraform:
# GitHub Actions deploy role (OIDC, no stored keys), ECR repository, S3 bucket for the index,
# IAM role and log group of the Lambda function. The function itself is created by
# .github/workflows/deploy-aws.yml. Validated and planned in CI; the live stack is the CloudFormation one.

locals {
  oidc_host    = "token.actions.githubusercontent.com"
  oidc_arn     = var.create_oidc_provider ? aws_iam_openid_connect_provider.github[0].arn : "arn:aws:iam::${var.account_id}:oidc-provider/${local.oidc_host}"
  repo_owner   = split("/", var.github_repo)[0]
  repo_name    = split("/", var.github_repo)[1]
  function_arn = "arn:aws:lambda:${var.region}:${var.account_id}:function:${var.function_name}"
  nova_resources = [
    "arn:aws:bedrock:*::foundation-model/amazon.nova-*",
    "arn:aws:bedrock:*:${var.account_id}:inference-profile/eu.amazon.nova-*",
  ]
}

resource "aws_iam_openid_connect_provider" "github" {
  count           = var.create_oidc_provider ? 1 : 0
  url             = "https://${local.oidc_host}"
  client_id_list  = ["sts.amazonaws.com"]
  thumbprint_list = ["6938fd4d98bab03faadb97b34396831e3780aea1"]
}

# ---------- container image ----------

resource "aws_ecr_repository" "api" {
  #checkov:skip=CKV_AWS_136:AES256 at rest is enough here; a KMS key costs 1 USD a month
  #checkov:skip=CKV_AWS_51:the deploy workflow pushes a tag per commit; the lifecycle rule keeps the last 3 images
  name         = var.function_name
  force_delete = true # like EmptyOnDelete: deleting the repository also deletes its images
  image_scanning_configuration {
    scan_on_push = true
  }
}

data "aws_iam_policy_document" "ecr_lambda_pull" {
  statement {
    sid     = "LambdaPull" # Lambda pulls the image itself: only for functions of this account and region
    actions = ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
    condition {
      test     = "StringLike"
      variable = "aws:sourceArn"
      values   = ["arn:aws:lambda:${var.region}:${var.account_id}:function:*"]
    }
  }
}

resource "aws_ecr_repository_policy" "api" {
  repository = aws_ecr_repository.api.name
  policy     = data.aws_iam_policy_document.ecr_lambda_pull.json
}

resource "aws_ecr_lifecycle_policy" "api" {
  repository = aws_ecr_repository.api.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "keep the last 3 images"
      selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 3 }
      action       = { type = "expire" }
    }]
  })
}

# ---------- index bucket ----------

resource "aws_s3_bucket" "index" {
  #checkov:skip=CKV_AWS_145:AES256 at rest; the index is rebuilt from public reports, no KMS key needed
  #checkov:skip=CKV_AWS_144:no cross-region replication: the index can be rebuilt
  #checkov:skip=CKV_AWS_21:no versioning: each deploy overwrites the index on purpose
  #checkov:skip=CKV_AWS_18:no access logging bucket for a personal project
  #checkov:skip=CKV2_AWS_61:objects are replaced at each deploy, a lifecycle rule adds nothing
  #checkov:skip=CKV2_AWS_62:no consumer for event notifications
  bucket_prefix = "finrag-index-"
}

resource "aws_s3_bucket_server_side_encryption_configuration" "index" {
  bucket = aws_s3_bucket.index.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_public_access_block" "index" {
  bucket                  = aws_s3_bucket.index.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# ---------- Lambda function role and logs ----------

resource "aws_cloudwatch_log_group" "function" {
  #checkov:skip=CKV_AWS_158:default CloudWatch encryption; a KMS key costs 1 USD a month
  #checkov:skip=CKV_AWS_338:7 days of logs on purpose (cost and personal data)
  name              = "/aws/lambda/${var.function_name}"
  retention_in_days = 7
}

data "aws_iam_policy_document" "lambda_trust" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

data "aws_iam_policy_document" "function" {
  statement {
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.function.arn}:*"]
  }
  statement {
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.index.arn]
  }
  statement {
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.index.arn}/*"]
  }
  statement {
    # Converse goes through bedrock:InvokeModel; the EU profile may route to any EU region
    actions   = ["bedrock:InvokeModel"]
    resources = local.nova_resources
  }
}

resource "aws_iam_role" "function" {
  name_prefix        = "finrag-function-"
  assume_role_policy = data.aws_iam_policy_document.lambda_trust.json
}

resource "aws_iam_role_policy" "function" {
  name   = "finrag-function"
  role   = aws_iam_role.function.id
  policy = data.aws_iam_policy_document.function.json
}

# ---------- GitHub Actions deploy role ----------

data "aws_iam_policy_document" "github_trust" {
  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]
    principals {
      type        = "Federated"
      identifiers = [local.oidc_arn]
    }
    condition {
      test     = "StringEquals"
      variable = "${local.oidc_host}:aud"
      values   = ["sts.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "${local.oidc_host}:sub" # both subject formats, main branch only
      values = [
        "repo:${var.github_repo}:ref:refs/heads/main",
        "repo:${local.repo_owner}@${var.github_owner_id}/${local.repo_name}@${var.github_repo_id}:ref:refs/heads/main",
      ]
    }
  }
}

data "aws_iam_policy_document" "deploy" {
  statement {
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }
  statement {
    actions = [
      "ecr:BatchCheckLayerAvailability", "ecr:BatchGetImage", "ecr:CompleteLayerUpload", "ecr:GetDownloadUrlForLayer",
      "ecr:InitiateLayerUpload", "ecr:PutImage", "ecr:UploadLayerPart", "ecr:DescribeImages",
    ]
    resources = [aws_ecr_repository.api.arn]
  }
  statement {
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.index.arn]
  }
  statement {
    actions   = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"]
    resources = ["${aws_s3_bucket.index.arn}/*"]
  }
  statement {
    actions = [
      "lambda:GetFunction", "lambda:GetFunctionConfiguration", "lambda:CreateFunction", "lambda:UpdateFunctionCode",
      "lambda:UpdateFunctionConfiguration", "lambda:GetFunctionUrlConfig", "lambda:CreateFunctionUrlConfig",
      "lambda:InvokeFunctionUrl", "lambda:InvokeFunction", "lambda:DeleteFunction", "lambda:DeleteFunctionUrlConfig",
    ]
    resources = [local.function_arn]
  }
  statement {
    actions   = ["iam:PassRole"]
    resources = [aws_iam_role.function.arn]
    condition {
      test     = "StringEquals"
      variable = "iam:PassedToService"
      values   = ["lambda.amazonaws.com"]
    }
  }
  statement {
    # dev/test evaluations run in GitHub Actions with these short-lived role credentials
    actions   = ["bedrock:InvokeModel"]
    resources = local.nova_resources
  }
}

resource "aws_iam_role" "deploy" {
  name_prefix          = "finrag-deploy-"
  assume_role_policy   = data.aws_iam_policy_document.github_trust.json
  max_session_duration = 3600
}

resource "aws_iam_role_policy" "deploy" {
  name   = "finrag-deploy"
  role   = aws_iam_role.deploy.id
  policy = data.aws_iam_policy_document.deploy.json
}
