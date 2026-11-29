# SPDX-License-Identifier: Apache-2.0
param(
    [Parameter(Mandatory, Position=0)] [ValidateSet('prepare', 'fuse', 'cancel', 'publish', 'cleanup')] [string] $Action,
    [Parameter(Mandatory, Position=1)] [string] $Work,
    [Parameter(Position=2)] [string] $ResultDirectory,
    [Parameter(Position=3)] [string] $Executable,
    [Parameter(Position=4)] [int] $FrameCount
)

$ErrorActionPreference = 'Stop'
$onWindows = [IO.Path]::DirectorySeparatorChar -eq '\'

function Write-Diagnostic([string] $Message) {
    [Console]::Error.WriteLine('OpenFocus Focus Stack: ' + $Message)
}

function Read-Unsigned($Reader, [int] $Width, [bool] $BigEndian) {
    if (-not $BigEndian) {
        switch ($Width) {
            2 { return $Reader.ReadUInt16() }
            4 { return $Reader.ReadUInt32() }
            8 { return $Reader.ReadUInt64() }
        }
    }
    $bytes = $Reader.ReadBytes($Width)
    if ($bytes.Length -ne $Width) { throw 'Incomplete TIFF directory.' }
    [Array]::Reverse($bytes)
    switch ($Width) {
        2 { return [BitConverter]::ToUInt16($bytes, 0) }
        4 { return [BitConverter]::ToUInt32($bytes, 0) }
        8 { return [BitConverter]::ToUInt64($bytes, 0) }
    }
}

function Read-StackTiff([string] $Path) {
    # Read only the first IFD, ICC, sample settings and strip/tile ranges.
    # Darktable writes classic TIFF. OpenFocus can also write BigTIFF.
    $stream = [IO.File]::OpenRead($Path)
    $reader = [IO.BinaryReader]::new($stream)
    try {
        $order = $reader.ReadUInt16()
        if ($order -ne 0x4949 -and $order -ne 0x4D4D) { throw 'Invalid TIFF byte order.' }
        $bigEndian = $order -eq 0x4D4D
        $version = Read-Unsigned $reader 2 $bigEndian
        if ($version -eq 43) {
            $offsetSize = 8
            $ifdCountSize = 8
            if ((Read-Unsigned $reader 2 $bigEndian) -ne 8 -or (Read-Unsigned $reader 2 $bigEndian) -ne 0) {
                throw 'Invalid BigTIFF header.'
            }
        } elseif ($version -eq 42) {
            $offsetSize = 4
            $ifdCountSize = 2
        } else {
            throw 'Invalid TIFF header.'
        }
        $ifd = Read-Unsigned $reader $offsetSize $bigEndian
        if ($ifd -lt $stream.Position -or $ifd -ge $stream.Length) { throw 'Missing TIFF directory.' }
        $stream.Position = $ifd
        $entries = Read-Unsigned $reader $ifdCountSize $bigEndian
        if ($entries -gt 4096) { throw 'Invalid TIFF directory length.' }
        $tags = @{}
        $wanted = @(256, 257, 258, 262, 273, 277, 279, 324, 325, 339, 34675)
        $sizes = @{ 3 = 2; 4 = 4; 16 = 8 }
        for ($entry = 0; $entry -lt $entries; $entry++) {
            $tag = [int](Read-Unsigned $reader 2 $bigEndian)
            $type = Read-Unsigned $reader 2 $bigEndian
            $count = Read-Unsigned $reader $offsetSize $bigEndian
            $valuePosition = $stream.Position
            $nextEntry = $valuePosition + $offsetSize
            if ($wanted -contains $tag) {
                if ($tag -eq 34675) {
                    if ($type -ne 7 -or $count -lt 128 -or $count -gt 16MB) { throw 'Invalid TIFF ICC tag.' }
                    $size = 1
                } else {
                    $size = $sizes[[int]$type]
                    if (-not $size -or $count -lt 1 -or $count -gt 1000000) { throw 'Invalid TIFF numeric tag.' }
                }
                $length = $count * $size
                if ($length -gt $offsetSize) {
                    $stream.Position = Read-Unsigned $reader $offsetSize $bigEndian
                }
                if ($stream.Position + $length -gt $stream.Length) { throw 'Truncated TIFF tag.' }
                if ($tag -eq 34675) {
                    $tags[$tag] = [Convert]::ToBase64String($reader.ReadBytes([int]$count))
                } else {
                    $values = switch ($size) {
                        2 { ,[uint16[]]::new([int]$count) }
                        4 { ,[uint32[]]::new([int]$count) }
                        8 { ,[uint64[]]::new([int]$count) }
                    }
                    $bytes = $reader.ReadBytes([int]$length)
                    if ($bigEndian -eq [BitConverter]::IsLittleEndian) {
                        for ($i = 0; $i -lt $length; $i += $size) { [Array]::Reverse($bytes, $i, $size) }
                    }
                    [Buffer]::BlockCopy($bytes, 0, $values, 0, [int]$length)
                    $tags[$tag] = $values
                }
            }
            $stream.Position = $nextEntry
        }
        if ((Read-Unsigned $reader $offsetSize $bigEndian) -ne 0) { throw 'TIFF contains more than one page.' }
        if ($tags[256].Count -ne 1 -or $tags[257].Count -ne 1 -or $tags[256][0] -eq 0 -or $tags[257][0] -eq 0 -or
            $tags[258].Count -ne 3 -or @($tags[258] -ne 16).Count -or $tags[262].Count -ne 1 -or $tags[262][0] -ne 2 -or
            $tags[277].Count -ne 1 -or $tags[277][0] -ne 3 -or
            ($tags.ContainsKey(339) -and ($tags[339].Count -ne 3 -or @($tags[339] -ne 1).Count)) -or -not $tags[34675]) {
            throw 'Expected an RGB TIFF with 16-bit unsigned samples and an ICC profile.'
        }
        $offsets = $tags[273]
        $lengths = $tags[279]
        if ($tags.ContainsKey(324)) { $offsets = $tags[324]; $lengths = $tags[325] }
        if (-not $offsets -or $offsets.Count -ne $lengths.Count) { throw 'Missing TIFF pixel data.' }
        $fileSize = $stream.Length
        for ($i = 0; $i -lt $offsets.Count; $i++) {
            if ($offsets[$i] -eq 0 -or $lengths[$i] -eq 0 -or $offsets[$i] + $lengths[$i] -gt $fileSize) {
                throw 'Truncated TIFF pixel data.'
            }
        }
        return [pscustomobject]@{ Width = $tags[256][0]; Height = $tags[257][0]; Profile = $tags[34675] }
    } finally {
        $reader.Dispose()
    }
}

function Same-Render($Left, $Right) {
    return $Left.Width -eq $Right.Width -and $Left.Height -eq $Right.Height -and $Left.Profile -ceq $Right.Profile
}

function Remove-Work([string] $Path) {
    if ([IO.Directory]::Exists($Path)) { Remove-Item -LiteralPath $Path -Recurse -Force }
}

function Prepare-Stack {
    if (-not [IO.Path]::IsPathRooted($Executable) -or -not [IO.File]::Exists($Executable) -or
        ($onWindows -and [IO.Path]::GetExtension($Executable) -ine '.exe')) {
        throw 'Select the full path to the OpenFocus CLI executable.'
    }
    if (-not [IO.Directory]::Exists([IO.Path]::GetDirectoryName($Work)) -or
        -not [IO.Directory]::Exists([IO.Path]::GetDirectoryName($ResultDirectory))) {
        throw 'The temporary or destination folder does not exist.'
    }
    if ([IO.Directory]::Exists($Work) -or [IO.Directory]::Exists($ResultDirectory)) {
        throw 'A run folder with this identifier already exists.'
    }
    $madeWork = $false
    $madeResult = $false
    try {
        $null = [IO.Directory]::CreateDirectory($Work)
        $madeWork = $true
        $null = [IO.Directory]::CreateDirectory([IO.Path]::Combine($Work, 'frames'))
        $null = [IO.Directory]::CreateDirectory([IO.Path]::Combine($Work, 'scratch'))
        $null = [IO.Directory]::CreateDirectory($ResultDirectory)
        $madeResult = $true
    } catch {
        if ($madeWork) { Remove-Work $Work }
        if ($madeResult) { Remove-Work $ResultDirectory }
        throw
    }
}

function Stop-StackProcess($Process) {
    if ($Process.HasExited) { return }
    if ($onWindows) {
        # Windows PowerShell's .NET cannot terminate a process tree itself.
        $null = & "$env:SystemRoot\System32\taskkill.exe" /F /T /PID $Process.Id 2>$null
        if (-not $Process.HasExited) { $Process.Kill() }
    } else {
        $Process.Kill($true)
    }
    $Process.WaitForExit()
}

function Invoke-Stack([string] $Frames, [string] $Scratch, [string] $Result, [string] $CancelFile) {
    $info = [Diagnostics.ProcessStartInfo]::new()
    $info.FileName = $Executable
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.EnvironmentVariables['TMP'] = $Scratch
    $info.EnvironmentVariables['TEMP'] = $Scratch
    $info.EnvironmentVariables['TMPDIR'] = $Scratch
    $info.EnvironmentVariables['PYTHONUTF8'] = '1'
    $arguments = @('--input', $Frames, '--output', $Result, '--frame-order', 'name', '--sort', 'off',
        '--align', 'none', '--no-exposure-match', '--temp-dir', $Scratch)
    if ($info.PSObject.Properties['ArgumentList']) {
        foreach ($argument in $arguments) { $info.ArgumentList.Add($argument) }
    } else {
        # These are switches or absolute paths ending with our fixed leaves.
        # Windows file paths cannot contain quotes and none end in a backslash.
        $info.Arguments = ($arguments | ForEach-Object { '"' + $_ + '"' }) -join ' '
    }
    $timer = if ($env:OPENFOCUS_DARKTABLE_TIMINGS -eq '1') { [Diagnostics.Stopwatch]::StartNew() }
    $process = [Diagnostics.Process]::Start($info)
    try {
        if ($timer) { Write-Diagnostic 'timing cli_started' }
        while (-not $process.WaitForExit(200)) {
            if ([IO.File]::Exists($CancelFile)) {
                Stop-StackProcess $process
                return 6
            }
        }
        if ($process.ExitCode -ne 0) {
            Write-Diagnostic "The OpenFocus CLI exited with code $($process.ExitCode)."
            return 5
        }
        return 0
    } finally {
        if (-not $process.HasExited) { Stop-StackProcess $process }
        if ($timer) { Write-Diagnostic ('timing cli_ms ' + $timer.ElapsedMilliseconds) }
        $process.Dispose()
    }
}

function Fuse-Stack {
    $frames = [IO.Path]::Combine($Work, 'frames')
    $scratch = [IO.Path]::Combine($Work, 'scratch')
    $cancelFile = [IO.Path]::Combine($Work, 'cancel')
    $result = [IO.Path]::Combine($ResultDirectory, 'result.tif')
    $reference = $null
    if ($FrameCount -lt 2) { return 3 }
    for ($index = 1; $index -le $FrameCount; $index++) {
        if ([IO.File]::Exists($cancelFile)) { return 6 }
        $path = [IO.Path]::Combine($frames, ('{0:D8}.tif' -f $index))
        try { $metadata = Read-StackTiff $path } catch {
            Write-Diagnostic "$path $($_.Exception.Message)"
            return 3
        }
        if ($reference -and -not (Same-Render $reference $metadata)) { return 4 }
        $reference = $metadata
    }
    if ([IO.File]::Exists($cancelFile)) { return 6 }
    $status = Invoke-Stack $frames $scratch $result $cancelFile
    if ($status -ne 0) { return $status }
    if ([IO.File]::Exists($cancelFile)) { return 6 }
    try { $metadata = Read-StackTiff $result } catch {
        Write-Diagnostic $_.Exception.Message
        return 5
    }
    if (-not (Same-Render $reference $metadata)) { return 5 }
    return 0
}

function Publish-Stack([string] $Staging, [string] $Destination, [string] $Token) {
    $staged = [IO.Path]::Combine($Staging, 'result.tif')
    for ($slot = 0; $slot -le 100; $slot++) {
        $suffix = if ($slot -eq 0) { '' } elseif ($slot -eq 100) { " $Token" } else { " $slot" }
        $path = [IO.Path]::Combine($Destination, ('OpenFocus Stack' + $suffix + '.tif'))
        if ([IO.File]::Exists($path + '.xmp') -or [IO.Directory]::Exists($path) -or [IO.File]::Exists($path)) { continue }
        try {
            # Both paths are on the output volume and File.Move refuses replacement.
            [IO.File]::Move($staged, $path)
            return (100 + $slot)
        } catch [IO.IOException] {
            if (-not [IO.Directory]::Exists($path) -and -not [IO.File]::Exists($path)) { throw }
        }
    }
    return 5
}

try {
    switch ($Action) {
        'prepare' { Prepare-Stack; exit 0 }
        'fuse' { exit (Fuse-Stack) }
        'cancel' {
            [IO.File]::WriteAllText([IO.Path]::Combine($Work, 'cancel'), '')
            exit 0
        }
        'publish' { exit (Publish-Stack $Work $ResultDirectory $Executable) }
        'cleanup' {
            try { Remove-Work $Work } finally { Remove-Work $ResultDirectory }
            exit 0
        }
    }
} catch {
    Write-Diagnostic $_.Exception.Message
    switch ($Action) {
        'prepare' { exit 2 }
        'fuse' { exit 5 }
        'publish' { exit 5 }
        default { exit 9 }
    }
}
