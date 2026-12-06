# Terraform for the Asura repository itself.
#
# Runs in HCP Terraform: org "SudiptaKoushikSarmah", workspace "AXXESSTRIAXIS"
# (ws-EjKNjbC5856xNcis), VCS-driven from axxess-triaxis/asura with the
# Terraform Working Directory set to "infra".
#
# Auth: set GITHUB_TOKEN as a sensitive *environment* variable on the workspace
# (fine-grained token, repository axxess-triaxis/asura, permissions:
# Administration read/write, Pages read/write, Metadata read).
#
# The import block adopts the existing repo instead of creating a new one.
# Settings below mirror what the repo has today (read 2026-12-04), so the first
# plan should show an import and few or no changes. Read that plan before applying.

terraform {
  required_version = ">= 1.5.0"

  required_providers {
    github = {
      source  = "integrations/github"
      version = "~> 6.0"
    }
  }
}

provider "github" {
  owner = "axxess-triaxis"
}

import {
  to = github_repository.asura
  id = "asura"
}

resource "github_repository" "asura" {
  name        = "asura"
  description = "A small language model and test bench for empirically testing AI research claims"
  visibility  = "public"

  topics = [
    "evaluation",
    "llm",
    "machine-learning",
    "python",
    "pytorch",
    "research",
    "small-language-model",
  ]

  has_issues      = true
  has_projects    = true
  has_wiki        = true
  has_discussions = false
  is_template     = false

  allow_merge_commit     = true
  allow_squash_merge     = true
  allow_rebase_merge     = true
  delete_branch_on_merge = false

  # GitHub Pages is left out on purpose: it already exists and is deployed by
  # .github/workflows/docs.yml. The provider's inline pages block is deprecated,
  # and declaring it here would make Terraform try to create Pages again.

  # Never delete the repo from Terraform: a destroy archives it instead,
  # and Terraform refuses to plan a destroy at all.
  archive_on_destroy = true

  lifecycle {
    prevent_destroy = true
  }
}

output "repo_url" {
  value = github_repository.asura.html_url
}

output "docs_url" {
  value = "https://axxess-triaxis.github.io/asura/"
}
