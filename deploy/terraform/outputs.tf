output "deploy_role_arn" {
  description = "Put this in the GitHub repository variable AWS_ROLE_ARN"
  value       = aws_iam_role.deploy.arn
}

output "function_role_arn" {
  value = aws_iam_role.function.arn
}

output "image_repo_uri" {
  value = aws_ecr_repository.api.repository_url
}

output "index_bucket_name" {
  value = aws_s3_bucket.index.id
}
