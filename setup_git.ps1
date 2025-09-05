# PowerShell script để setup Git repository
# Chạy từng lệnh này trong PowerShell

Write-Host "=== Setting up Git Repository ===" -ForegroundColor Green

# 1. Initialize Git repository
git init -b main
Write-Host "✅ Git repository initialized" -ForegroundColor Green

# 2. Add all code files (excluding artifacts due to .gitignore)
git add .gitignore
git add README.md
git add LICENSE
git add CITATION.cff
git add conda.yml
git add requirements.txt
git add benchmark_oulad.py
git add plots.py
git add tables.py
git add splits.json
git add Makefile
git add scripts/
git add tests/
Write-Host "✅ Files added to staging" -ForegroundColor Green

# 3. Check status
Write-Host "📋 Current status:" -ForegroundColor Yellow
git status

# 4. Initial commit
git commit -m "Camera-ready artifacts (code only)"
Write-Host "✅ Initial commit created" -ForegroundColor Green

# 5. Set remote repository
git remote add origin https://github.com/nguyentrungkiet/oulad-leakage-free-benchmark.git
Write-Host "✅ Remote repository set" -ForegroundColor Green

# 6. Push to GitHub (you need to create the repo on GitHub first)
Write-Host "🚀 About to push to GitHub..." -ForegroundColor Yellow
Write-Host "Make sure you've created the repository on GitHub first!" -ForegroundColor Red
git push -u origin main

# 7. Create and push version tag
git tag v1.0.0
git push origin v1.0.0
Write-Host "✅ Version tag v1.0.0 created and pushed" -ForegroundColor Green

# 8. Get commit hash for documentation
$commitHash = git rev-parse --short HEAD
Write-Host "📝 Commit hash: $commitHash" -ForegroundColor Cyan

Write-Host "=== Repository setup complete! ===" -ForegroundColor Green
