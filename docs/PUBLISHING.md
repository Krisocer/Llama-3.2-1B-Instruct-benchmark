# Publish your own GitHub starter repository

The deliverable is a local Git repository and source archive. It has not been published to an account. Choose a name such as `llama-1b-benchmark-starter` and check that credentials, weights, caches, and restricted student data are excluded before uploading.

With GitHub CLI installed and authenticated, run the following from the repository root, replacing OWNER with your account or organization:

```bash
gh repo create OWNER/llama-1b-benchmark-starter --private --source . --remote origin --push
```

Alternatively, create an empty repository on GitHub and follow its instructions to add a remote and push. For a public teaching template, review the contents and licenses, change visibility to public, and enable Template repository in Settings. Students can then choose "Use this template" to create their own assignment repositories.

GitHub Actions includes lightweight checks and a CPU tiny Llama integration test. It requires no HF token and downloads no gated model weights. Passing CI does not prove that the target model has completed evaluation. Remote CI status becomes available after pushing to GitHub. See [VALIDATION.md](VALIDATION.md) for local verification records.
