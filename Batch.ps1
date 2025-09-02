<#PSScriptInfo
.VERSION 1.3.5
.GUID 7f9d3a5c-7c8f-4f7c-9a9d-3dfdd2ad0b44
.AUTHOR DJ Stomp <85457381+DJStompZone@users.noreply.github.com>
.COPYRIGHT (c) DJ Stomp. MIT License.
.PROJECTURI https://github.com/DJStompZone/YuE-exllamav2
#>

<#
.SYNOPSIS
Sequential batch runner for YuE inference with optional cooldown and overall progress.

.DESCRIPTION
Runs .\yue-inference.ps1 sequentially across runs (letters) and sections.
Invokes the child script directly on the main thread with optional cooldown between invocations.
Overall progress bar shows by default; use -HideOverallProgress to disable.

.PARAMETER ProjectName
Logical name under ./output/<ProjectName>.

.PARAMETER LyricsPrefix
Section 1 -> "<LyricsPrefix>.txt"; section k>1 -> "<LyricsPrefix>.<k>.txt".

.PARAMETER SectionPrefix
Folder prefix for section directories, e.g., "section" -> section1, section2, ...

.PARAMETER Sections
Number of sections per run.

.PARAMETER RunLetters
Explicit run letters (e.g., a,b,c). Mutually exclusive with RunCount.

.PARAMETER RunCount
Count of sequential letters from 'a' (1->a, 2->a,b, ... 26->a..z). Ignored if RunLetters provided.

.PARAMETER InferenceScript
Path to YuE inference script (default: .\yue-inference.ps1).

.PARAMETER OutputRoot
Root output folder (default: .\output).

.PARAMETER PassThroughArgs
Hashtable of extra params to pass to the inference script (booleans supported), e.g.:
  @{ SkipPreflight = $true; UseDefaults = $true; Stage1UseExl2 = $true }

.PARAMETER CooldownSeconds
Optional sleep between invocations (default 0).

.PARAMETER HideOverallProgress
If set, hide the simple Write-Progress bar.

# Uses built-in -WhatIf/-Confirm from SupportsShouldProcess.
#>

[CmdletBinding(SupportsShouldProcess)]
param(
    [Parameter()][ValidateNotNullOrEmpty()][string]$ProjectName = "gravy",
    [Parameter()][ValidateNotNullOrEmpty()][string]$LyricsPrefix = "lyrics",
    [Parameter()][ValidateNotNullOrEmpty()][string]$SectionPrefix = "section",
    [Parameter()][ValidateRange(1, 999)][int]$Sections = 5,

    [Parameter(ParameterSetName = "Letters")][ValidatePattern("^[a-z](,[a-z])*$")][string]$RunLetters,
    [Parameter(ParameterSetName = "Count")][ValidateRange(1,26)][int]$RunCount = 4,

    [Parameter()][ValidateNotNullOrEmpty()][string]$InferenceScript = "$($env:userprofile)/CodeProjects/YuE-exllamav2/yue-inference.ps1",
    [Parameter()][ValidateNotNullOrEmpty()][string]$OutputRoot = "$($env:userprofile)/CodeProjects/YuE-exllamav2/output",

    [Parameter()][hashtable]$PassThroughArgs = @{ SkipPreflight = $true; UseDefaults = $true },

    [Parameter()][ValidateRange(0, 86400)][int]$CooldownSeconds = 0,

    [Parameter()][switch]$HideOverallProgress
)

if ($HideOverallProgress) {
    $ProgressPreference = 'SilentlyContinue'
} else {
    $ProgressPreference = 'Continue'
}

$ErrorActionPreference = "Continue"

foreach ($name in 'OutputRoot','ProjectName','LyricsPrefix','SectionPrefix') {
    if ([string]::IsNullOrWhiteSpace((Get-Variable $name -ValueOnly))) {
        throw "Parameter '$name' cannot be null/empty."
    }
}

function inspect-error {param([System.Management.Automation.ErrorRecord]$er_rec) ;write-host "$('='*70)`n" ;$temp_error = $er_rec ; @('exception','scriptstacktrace').foreach({write-host "=== [$($_)] ===`n$($temp_error.$_)`n"}); write-host ("="*70) ; write-host "`n"}

function Resolve-RunLetters {
    param([string]$Letters,[int]$Count)
    if ($PSCmdlet.ParameterSetName -eq "Letters") {
        return ($Letters -split ',') | ForEach-Object { $_.Trim() }
    }
    $alpha = 97..122 | ForEach-Object { [string]([char]$_) }
    return $alpha[0..($Count-1)]
}

function Get-SectionLyricsPath {
    param([string]$Prefix,[int]$SectionIndex)
    if ($SectionIndex -eq 1) { return "$Prefix.txt" }
    return "$Prefix.$SectionIndex.txt"
}

function Get-SectionOutDirPath {
    param(
        [Parameter(Mandatory)][ValidateNotNullOrEmpty()][string]$Root,
        [Parameter(Mandatory)][ValidateNotNullOrEmpty()][string]$Project,
        [Parameter(Mandatory)][ValidateNotNullOrEmpty()][string]$RunLetter,
        [Parameter(Mandatory)][ValidateNotNullOrEmpty()][string]$SectionPrefix,
        [Parameter(Mandatory)][ValidateRange(1,999)][int]$SectionIndex
    )
    $projDir    = Join-Path -Path $Root -ChildPath $Project
    $runDir     = Join-Path -Path $projDir -ChildPath ("run-$RunLetter")
    $sectionDir = Join-Path -Path $runDir -ChildPath ("{0}{1}" -f $SectionPrefix, $SectionIndex)
    return $sectionDir
}

function Ensure-Directory {
    param([Parameter(Mandatory)][ValidateNotNullOrEmpty()][string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) {
        if ($PSCmdlet.ShouldProcess($Path, "Create Directory")) {
            [System.IO.Directory]::CreateDirectory($Path) | Out-Null
        }
    }
    return $Path
}

function Build-ParamHash {
    param([string]$LyricsPath,[string]$OutputDir,[hashtable]$ExtraArgs)
    $paramHash = [ordered]@{ LyricsTxt = $LyricsPath; OutputDir = $OutputDir }
    if ($ExtraArgs) { foreach ($k in $ExtraArgs.Keys) { $paramHash[$k] = $ExtraArgs[$k] } }
    return $paramHash
}

function Format-Preview {
    param([string]$ScriptPath,[hashtable]$ParamHash)
    $parts = @($ScriptPath)
    foreach ($k in $ParamHash.Keys) {
        $v = $ParamHash[$k]
        if ($v -is [bool]) {
            $parts += "-$($k):$($v)"
        } elseif ($v -is [switch]) {
            $parts += "-$($k):$($v.IsPresent)"
        } else {
            $sv = [string]$v
            if ($sv -match '\s|["'']') { $sv = '"' + ($sv.Replace('"','`"')) + '"' }
            $parts += "-$($k)"
            $parts += $sv
        }
    }
    return ($parts -join ' ')
}

function Update-OverallProgress {
    param([int]$Completed,[int]$Total,[datetime]$StartTime,[string]$CurrentOp = "")
    if ($HideOverallProgress) { return }
    $elapsed = (Get-Date) - $StartTime
    $pct = if ($Total -gt 0) { [int][math]::Floor(($Completed / $Total) * 100) } else { 0 }
    if ($Completed -gt 0) {
        $avgSec = $elapsed.TotalSeconds / $Completed
        $remainingSec = [int][math]::Round($avgSec * ($Total - $Completed), 0)
        $status = "ETA ~ {0:g}" -f ([timespan]::FromSeconds($remainingSec))
    } else {
        $status = "Estimating..."
    }
    Write-Progress -Id 1 -Activity "YuE Batch Inference" -Status $status -PercentComplete $pct -CurrentOperation $CurrentOp
}

# Prep
$letters    = Resolve-RunLetters -Letters $RunLetters -Count $RunCount
$scriptPath = Resolve-Path -LiteralPath $InferenceScript
$outRoot    = [System.IO.Path]::GetFullPath($OutputRoot)

$work = @()
foreach ($letter in $letters) {
    for ($s = 1; $s -le $Sections; $s++) {
        $lyricsRel = Get-SectionLyricsPath -Prefix $LyricsPrefix -SectionIndex $s
        $lyricsPath = Resolve-Path -LiteralPath $lyricsRel -ErrorAction SilentlyContinue
        if (-not $lyricsPath) {
            $msg = "Missing lyrics file: $lyricsRel for section $s (run $letter)."
            if ($PSCmdlet.ShouldProcess($msg, "Skip missing")) { Write-Warning $msg }
            continue
        }
        $outDir = Get-SectionOutDirPath -Root $outRoot -Project $ProjectName -RunLetter $letter -SectionPrefix $SectionPrefix -SectionIndex $s
        $work += [pscustomobject]@{
            RunLetter   = $letter
            Section     = $s
            LyricsPath  = $lyricsPath.Path
            OutputDir   = $outDir
            OpName      = "run-$letter section$s"
        }
    }
}

if ($work.Count -eq 0) { Write-Error "No work items were created. Check your lyrics files and parameters."; exit 1 }

# Main loop
$startTime = Get-Date
$completed = 0
$total = $work.Count
Update-OverallProgress -Completed $completed -Total $total -StartTime $startTime -CurrentOp "starting"
$wavFilePath = "C:\Users\desco\Downloads\1up.wav"
$castleWavPath = "C:\Users\desco\Downloads\castle-complete.wav"
$player = New-Object System.Media.SoundPlayer $wavFilePath

$whatIfSet = $PSBoundParameters.ContainsKey('WhatIf')  # Detect built-in -WhatIf

foreach ($w in $work) {
    $sectionDir = Ensure-Directory -Path $w.OutputDir

    $paramHash = Build-ParamHash -LyricsPath $w.LyricsPath -OutputDir $sectionDir -ExtraArgs $PassThroughArgs
    $preview = Format-Preview -ScriptPath $scriptPath.Path -ParamHash $paramHash

    if ($PSCmdlet.ShouldProcess($preview, "Invoke YuE Inference")) {
        if ($whatIfSet) {
            [Console]::Error.WriteLine("[WhatIf] $preview")
        } else {
            & $scriptPath.Path @paramHash -ev +batcherrors -ea "continue"
            if ($LASTEXITCODE -ne $null -and $LASTEXITCODE -ne 0) {
                [Console]::Error.WriteLine("Child exited with code $LASTEXITCODE for $($w.OpName)")
            }
        }
    } elseif ($whatIfSet) {
        [Console]::Error.WriteLine("[WhatIf] $preview")
    }

    $completed++
    Update-OverallProgress -Completed $completed -Total $total -StartTime $startTime -CurrentOp $w.OpName

    if ($CooldownSeconds -gt 0 -and $completed -lt $total) {
        Start-Sleep -Seconds $CooldownSeconds
    }
    $player.Play()
}

$player = New-Object System.Media.SoundPlayer $castleWavPath
$player.Play()
Update-OverallProgress -Completed $total -Total $total -StartTime $startTime -CurrentOp "done"
if (-not $HideOverallProgress) { Write-Progress -Id 1 -Activity "YuE Batch Inference" -Completed }

write-host $batcherrors.invocationinfo
$batcherrors.foreach({inspect-error $_})
