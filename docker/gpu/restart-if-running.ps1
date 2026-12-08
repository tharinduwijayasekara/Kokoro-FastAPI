# PowerShell script to restart Docker Compose if container has been running for over 1 hour
# Set the working directory to the docker/gpu folder
Set-Location -Path (Split-Path -Parent $MyInvocation.MyCommand.Path)

# Get the service name from docker-compose.yml
$serviceName = "kokoro-tts"
$projectName = "kokoro-fastapi-gpu"

# Get running containers for this project
$container = docker ps --filter "label=com.docker.compose.service=$serviceName" --filter "label=com.docker.compose.project=$projectName" --format "{{.ID}}" | Select-Object -First 1

if (-not $container) {
    Write-Output "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') - No running container found for $serviceName"
    exit 0
}

# Get container creation time
$createdTime = docker inspect $container --format "{{.Created}}" | ForEach-Object { [DateTime]::Parse($_) }
$currentTime = Get-Date
$uptime = $currentTime - $createdTime

# Check if uptime is greater than 1 hour (3600 seconds)
if ($uptime.TotalSeconds -gt 3600) {
    Write-Output "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') - Container uptime: $([Math]::Floor($uptime.TotalHours)) hours $($uptime.Minutes) minutes. Restarting..."
    docker compose down
    docker compose up -d
    Write-Output "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') - Restart completed."
} else {
    Write-Output "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') - Container uptime: $([Math]::Floor($uptime.TotalMinutes)) minutes. Skipping restart (needs >1 hour uptime)."
}
