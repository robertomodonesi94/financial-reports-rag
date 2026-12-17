variable "region" {
  type    = string
  default = "eu-north-1"
}

variable "account_id" {
  type        = string
  description = "AWS account id, used in ARNs (passed in, so `plan` needs no AWS call to find it)"
  validation {
    condition     = can(regex("^[0-9]{12}$", var.account_id))
    error_message = "account_id must be 12 digits."
  }
}

variable "github_repo" {
  type        = string
  default     = "robertomodonesi94/financial-reports-rag"
  description = "owner/name of the only repository allowed to deploy (main branch only)"
}

variable "github_owner_id" {
  type        = string
  default     = "352986755"
  description = "numeric id of the repository owner (GitHub now puts it in the OIDC subject claim)"
}

variable "github_repo_id" {
  type        = string
  default     = "1453364880"
  description = "numeric id of the repository (also in the subject claim)"
}

variable "create_oidc_provider" {
  type        = bool
  default     = true
  description = "false if the account already has the token.actions.githubusercontent.com provider"
}

variable "function_name" {
  type    = string
  default = "finrag-api"
}
