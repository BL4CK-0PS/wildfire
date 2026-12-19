param(
  [int]$Port = 8080,
  [string]$ApiBase = "http://127.0.0.1:8000"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$prefix = "http://127.0.0.1:$Port/"
$listener = New-Object System.Net.HttpListener
$listener.Prefixes.Add($prefix)

function Get-ContentType([string]$path) {
  switch ([System.IO.Path]::GetExtension($path).ToLower()) {
    ".html" { "text/html; charset=utf-8" }
    ".css"  { "text/css; charset=utf-8" }
    ".js"   { "application/javascript; charset=utf-8" }
    ".json" { "application/json; charset=utf-8" }
    ".svg"  { "image/svg+xml" }
    ".png"  { "image/png" }
    ".jpg"  { "image/jpeg" }
    ".jpeg" { "image/jpeg" }
    ".ico"  { "image/x-icon" }
    default { "application/octet-stream" }
  }
}

try {
  $listener.Start()
  Write-Host "THE FIRELINE frontend serving at $prefix"
  Write-Host "Static root: $root"
  Write-Host "Proxying /api/* to $ApiBase"
  Write-Host "Press Ctrl+C to stop."

  while ($listener.IsListening) {
    $context = $listener.GetContext()
    try {
      $req = $context.Request
      $res = $context.Response
      $localPath = $req.Url.LocalPath

      if ($localPath.StartsWith("/api/")) {
        # Proxy to backend API (avoids CORS issues without modifying backend)
        $target = $ApiBase.TrimEnd('/') + $localPath
        if ($req.Url.Query) { $target += $req.Url.Query }
        $bodyBytes = $null
        if ($req.HasEntityBody) {
          $ms = New-Object System.IO.MemoryStream
          $req.InputStream.CopyTo($ms)
          $bodyBytes = $ms.ToArray()
          $ms.Dispose()
        }
        $method = $req.HttpMethod
        $proxyReq = [System.Net.HttpWebRequest]::Create($target)
        $proxyReq.Method = $method
        $proxyReq.ContentType = $req.ContentType
        if ($bodyBytes -and $bodyBytes.Length -gt 0) {
          $proxyReq.ContentLength = $bodyBytes.Length
          $reqStream = $proxyReq.GetRequestStream()
          $reqStream.Write($bodyBytes, 0, $bodyBytes.Length)
          $reqStream.Close()
        } elseif ($method -eq "POST" -or $method -eq "PUT" -or $method -eq "PATCH") {
          $proxyReq.ContentLength = 0
        }
        try {
          $proxyRes = [System.Net.HttpWebResponse]$proxyReq.GetResponse()
          $status = [int]$proxyRes.StatusCode
          $outStream = $proxyRes.GetResponseStream()
          $ms2 = New-Object System.IO.MemoryStream
          $outStream.CopyTo($ms2)
          $outBytes = $ms2.ToArray()
          $ms2.Dispose(); $outStream.Close(); $proxyRes.Close()
          $res.StatusCode = $status
          $res.ContentType = $proxyRes.Headers["Content-Type"]
          $res.OutputStream.Write($outBytes, 0, $outBytes.Length)
        } catch [System.Net.WebException] {
          $webRes = $_.Exception.Response
          if ($webRes) {
            $resp = [System.Net.HttpWebResponse]$webRes
            $ms3 = New-Object System.IO.MemoryStream
            $resp.GetResponseStream().CopyTo($ms3)
            $outBytes = $ms3.ToArray()
            $ms3.Dispose(); $resp.Close()
            $res.StatusCode = [int]$resp.StatusCode
            $res.ContentType = $resp.Headers["Content-Type"]
            $res.OutputStream.Write($outBytes, 0, $outBytes.Length)
          } else {
            $msg = [Text.Encoding]::UTF8.GetBytes("{""error"":""API proxy failed: $($ApiBase) unreachable""}")
            $res.StatusCode = 502
            $res.ContentType = "application/json; charset=utf-8"
            $res.OutputStream.Write($msg, 0, $msg.Length)
          }
        }
        $res.Close()
        continue
      }

      if ($localPath -eq "/") { $localPath = "/index.html" }
      $safePath = $localPath.TrimStart("/").Replace("/", [System.IO.Path]::DirectorySeparatorChar.ToString())
      $fullPath = [System.IO.Path]::GetFullPath((Join-Path $root $safePath))
      $rootFull = [System.IO.Path]::GetFullPath($root)
      if (-not $fullPath.StartsWith($rootFull)) {
        $res.StatusCode = 403
        $bytes = [Text.Encoding]::UTF8.GetBytes("Forbidden")
        $res.OutputStream.Write($bytes,0,$bytes.Length)
        $res.Close()
        continue
      }
      if (-not (Test-Path $fullPath -PathType Leaf)) {
        $res.StatusCode = 404
        $bytes = [Text.Encoding]::UTF8.GetBytes("Not found")
        $res.OutputStream.Write($bytes,0,$bytes.Length)
        $res.Close()
        continue
      }
      $bytes = [System.IO.File]::ReadAllBytes($fullPath)
      $res.StatusCode = 200
      $res.ContentType = Get-ContentType $fullPath
      $res.ContentLength64 = $bytes.Length
      $res.OutputStream.Write($bytes, 0, $bytes.Length)
      $res.Close()
    } catch {
      try {
        $context.Response.StatusCode = 500
        $msg = [Text.Encoding]::UTF8.GetBytes("Server error")
        $context.Response.OutputStream.Write($msg,0,$msg.Length)
        $context.Response.Close()
      } catch {}
    }
  }
} finally {
  if ($listener.IsListening) { $listener.Stop() }
  $listener.Close()
}
