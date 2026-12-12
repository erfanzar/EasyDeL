// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Anti-SSRF address validation and pinned-IP Hyper upstream connector.
//!
//! Guarantees that upstream dialing connects directly to the validated, pinned
//! `SocketAddr` (derived from `cell_head_ip`) with zero DNS lookups on the
//! request path, blocking cloud metadata, link-local, loopback, unique-local,
//! and unpinned private/RFC1918 addresses unless `--allow-loopback-upstreams`
//! is explicitly enabled.

use std::fmt;
use std::future::Future;
use std::io;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use http::Uri;
use hyper::rt::{Read, ReadBufCursor, Write};
use hyper_util::client::legacy::connect::{Connected, Connection};
use hyper_util::rt::TokioIo;
use rustls::ClientConfig;
use rustls_pki_types::ServerName;
use serde::Serialize;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpStream;
use tokio_rustls::client::TlsStream;
use tokio_rustls::TlsConnector;
use tower_service::Service;
use url::Url;

/// Structured anti-SSRF rejection reason.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SsrfError {
    pub code: &'static str,
    pub message: String,
}

impl fmt::Display for SsrfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for SsrfError {}

impl SsrfError {
    fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

/// Validated upstream target with an explicit pinned socket address.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PinnedEndpoint {
    pub scheme: String,
    pub host_header: String,
    pub sni_hostname: String,
    pub pinned_ip: IpAddr,
    pub port: u16,
    pub base_path: String,
}

impl PinnedEndpoint {
    pub fn socket_addr(&self) -> SocketAddr {
        SocketAddr::new(self.pinned_ip, self.port)
    }
}

/// Normalize IPv4-mapped IPv6 addresses (`::ffff:a.b.c.d`) to plain IPv4.
pub fn normalize_ip(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
            Some(v4) => IpAddr::V4(v4),
            None => IpAddr::V6(v6),
        },
        IpAddr::V4(v4) => IpAddr::V4(v4),
    }
}

fn is_ipv6_link_local(v6: Ipv6Addr) -> bool {
    (v6.segments()[0] & 0xffc0) == 0xfe80
}

fn is_ipv6_unique_local(v6: Ipv6Addr) -> bool {
    (v6.segments()[0] & 0xfe00) == 0xfc00
}

fn is_ipv4_cgnat(v4: Ipv4Addr) -> bool {
    let octets = v4.octets();
    octets[0] == 100 && (octets[1] & 0xc0) == 64
}

fn is_ipv4_this_network(v4: Ipv4Addr) -> bool {
    v4.octets()[0] == 0
}

/// Check if an IP address is private (RFC 1918) or CGNAT (RFC 6598).
pub fn is_private_or_cgnat(ip: IpAddr) -> bool {
    match normalize_ip(ip) {
        IpAddr::V4(v4) => v4.is_private() || is_ipv4_cgnat(v4),
        IpAddr::V6(v6) => is_ipv6_unique_local(v6),
    }
}

/// Validate a probe/upstream IP matching Eyvan's `_checked_probe_address` contract.
///
/// Rejects unspecified (`0.0.0.0`, `::`), loopback (`127/8`, `::1`), link-local
/// (`169.254/16`, `fe80::/10`), IPv6 unique-local (`fc00::/7`), multicast,
/// broadcast, and IPv4 `0.0.0.0/8`.
pub fn checked_probe_address(ip: IpAddr) -> Result<IpAddr, SsrfError> {
    let norm = normalize_ip(ip);
    match norm {
        IpAddr::V4(v4) => {
            if v4.is_unspecified() || is_ipv4_this_network(v4) {
                return Err(SsrfError::new(
                    "unspecified_address",
                    "upstream endpoint must not resolve to an unspecified address",
                ));
            }
            if v4.is_loopback() {
                return Err(SsrfError::new(
                    "loopback_address",
                    "upstream endpoint must not resolve to a loopback address",
                ));
            }
            if v4.is_link_local() {
                return Err(SsrfError::new(
                    "link_local_address",
                    "upstream endpoint must not resolve to a link-local or metadata address",
                ));
            }
            if v4.is_multicast() || v4.is_broadcast() {
                return Err(SsrfError::new(
                    "special_address",
                    "upstream endpoint must not resolve to multicast or broadcast",
                ));
            }
            Ok(IpAddr::V4(v4))
        }
        IpAddr::V6(v6) => {
            if v6.is_unspecified() {
                return Err(SsrfError::new(
                    "unspecified_address",
                    "upstream endpoint must not resolve to an unspecified address",
                ));
            }
            if v6.is_loopback() {
                return Err(SsrfError::new(
                    "loopback_address",
                    "upstream endpoint must not resolve to a loopback address",
                ));
            }
            if is_ipv6_link_local(v6) {
                return Err(SsrfError::new(
                    "link_local_address",
                    "upstream endpoint must not resolve to a link-local address",
                ));
            }
            if is_ipv6_unique_local(v6) {
                return Err(SsrfError::new(
                    "unique_local_address",
                    "upstream endpoint must not resolve to a unique-local IPv6 address",
                ));
            }
            if v6.is_multicast() {
                return Err(SsrfError::new(
                    "special_address",
                    "upstream endpoint must not resolve to multicast",
                ));
            }
            Ok(IpAddr::V6(v6))
        }
    }
}

fn parse_ip_str(raw: &str) -> Option<IpAddr> {
    let trimmed = raw.trim().trim_start_matches('[').trim_end_matches(']');
    trimmed.parse::<IpAddr>().ok()
}

/// Validate `endpoint_url` against `pinned_cell_ip` and produce a pinned dial target.
///
/// Rules:
/// - Scheme must be `http` or `https`; userinfo (`user:pass@`) is always rejected.
/// - Cloud metadata / link-local (`169.254.0.0/16`, `fe80::/10`), unspecified,
///   multicast, and broadcast addresses are ALWAYS rejected (even in loopback mode).
/// - When `allow_loopback` is `false` (default):
///   - Loopback and IPv6 unique-local (`fc00::/7`) are rejected.
///   - If `pinned_cell_ip` is provided, it must parse to a valid checked IP and
///     any IP literal in `endpoint_url` must equal it; dialing always uses the pinned IP.
///   - If `pinned_cell_ip` is absent, hostnames and private/RFC1918/CGNAT IPs are rejected
///     (zero unpinned private network reachability and zero DNS rebinding).
/// - When `allow_loopback` is `true` (explicit `--allow-loopback-upstreams` CLI flag):
///   - Loopback IPs (`127.0.0.1`, `::1`, `localhost`) and private IPs are permitted,
///     still disallowing link-local metadata and unspecified addresses.
pub fn validate_and_pin_endpoint(
    endpoint_url: &str,
    pinned_cell_ip: Option<&str>,
    allow_loopback: bool,
) -> Result<PinnedEndpoint, SsrfError> {
    let parsed = Url::parse(endpoint_url)
        .map_err(|e| SsrfError::new("invalid_url", format!("invalid endpoint URL: {e}")))?;

    let scheme = parsed.scheme();
    if scheme != "http" && scheme != "https" {
        return Err(SsrfError::new(
            "invalid_scheme",
            "upstream endpoint scheme must be http or https",
        ));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(SsrfError::new(
            "userinfo_forbidden",
            "upstream endpoint URL must not include userinfo credentials",
        ));
    }
    let Some(host_str) = parsed.host_str() else {
        return Err(SsrfError::new(
            "missing_host",
            "upstream endpoint URL must specify a host",
        ));
    };
    let port = parsed.port_or_known_default().ok_or_else(|| {
        SsrfError::new(
            "missing_port",
            "upstream endpoint port could not be determined",
        )
    })?;

    let url_ip = parse_ip_str(host_str).map(normalize_ip);
    let host_header = match parsed.port() {
        Some(explicit_port) => format!("{host_str}:{explicit_port}"),
        None => host_str.to_string(),
    };
    let sni_hostname = host_str
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_string();
    let base_path = parsed.path().trim_end_matches('/').to_string();

    if scheme == "https" && url_ip.is_none() {
        return Err(SsrfError::new(
            "non_ip_https_endpoint",
            "HTTPS upstream endpoints must use a literal numeric IP matching cell_head_ip",
        ));
    }

    if allow_loopback {
        let pinned_ip_opt = match pinned_cell_ip.filter(|s| !s.trim().is_empty()) {
            Some(raw) => Some(parse_ip_str(raw).map(normalize_ip).ok_or_else(|| {
                SsrfError::new(
                    "invalid_pinned_ip",
                    "pinned cell IP is not a valid IP address",
                )
            })?),
            None => None,
        };
        let target_ip = if let Some(ip) = url_ip {
            if let Some(pinned) = pinned_ip_opt {
                if ip != pinned {
                    return Err(SsrfError::new(
                        "pinned_ip_mismatch",
                        format!("endpoint IP {ip} does not match leased cell_head_ip {pinned}"),
                    ));
                }
            }
            ip
        } else if host_str.eq_ignore_ascii_case("localhost") {
            let local = IpAddr::V4(Ipv4Addr::LOCALHOST);
            if let Some(pinned) = pinned_ip_opt {
                if pinned != local && !pinned.is_loopback() {
                    return Err(SsrfError::new(
                        "pinned_ip_mismatch",
                        format!(
                            "endpoint host localhost does not match leased cell_head_ip {pinned}"
                        ),
                    ));
                }
            }
            local
        } else if let Some(pinned) = pinned_ip_opt {
            pinned
        } else {
            return Err(SsrfError::new(
                "unpinned_hostname",
                "hostname upstream requires a pinned IP address or localhost",
            ));
        };
        // Even in loopback dev mode, never permit link-local metadata, unspecified, multicast, or broadcast.
        match target_ip {
            IpAddr::V4(v4) => {
                if v4.is_unspecified()
                    || is_ipv4_this_network(v4)
                    || v4.is_link_local()
                    || v4.is_multicast()
                    || v4.is_broadcast()
                {
                    return Err(SsrfError::new(
                        "forbidden_address",
                        "link-local, unspecified, multicast, and broadcast addresses are forbidden",
                    ));
                }
            }
            IpAddr::V6(v6) => {
                if v6.is_unspecified() || is_ipv6_link_local(v6) || v6.is_multicast() {
                    return Err(SsrfError::new(
                        "forbidden_address",
                        "link-local, unspecified, and multicast addresses are forbidden",
                    ));
                }
            }
        }
        return Ok(PinnedEndpoint {
            scheme: scheme.to_string(),
            host_header,
            sni_hostname,
            pinned_ip: target_ip,
            port,
            base_path,
        });
    }

    // Strict anti-SSRF mode (production default).
    if let Some(pinned_raw) = pinned_cell_ip.filter(|s| !s.trim().is_empty()) {
        let raw_ip = parse_ip_str(pinned_raw).ok_or_else(|| {
            SsrfError::new(
                "invalid_pinned_ip",
                "pinned cell_head_ip must be a numeric IP address",
            )
        })?;
        let checked_pinned = checked_probe_address(raw_ip)?;

        if let Some(uip) = url_ip {
            let checked_url = checked_probe_address(uip)?;
            if checked_url != checked_pinned {
                return Err(SsrfError::new(
                    "pinned_ip_mismatch",
                    format!(
                        "endpoint IP {checked_url} does not match leased cell_head_ip {checked_pinned}"
                    ),
                ));
            }
        }
        return Ok(PinnedEndpoint {
            scheme: scheme.to_string(),
            host_header,
            sni_hostname,
            pinned_ip: checked_pinned,
            port,
            base_path,
        });
    }

    // Unpinned endpoint: must be a non-private, non-loopback, non-link-local IP literal.
    let Some(uip) = url_ip else {
        return Err(SsrfError::new(
            "unpinned_hostname",
            "unpinned hostname endpoints are rejected to prevent DNS rebinding",
        ));
    };
    let checked = checked_probe_address(uip)?;
    if is_private_or_cgnat(checked) {
        return Err(SsrfError::new(
            "unpinned_private_ip",
            format!("unpinned private/RFC1918 address {checked} is rejected without a matching cell_head_ip"),
        ));
    }

    Ok(PinnedEndpoint {
        scheme: scheme.to_string(),
        host_header,
        sni_hostname,
        pinned_ip: checked,
        port,
        base_path,
    })
}

/// Stream wrapper supporting both plain TCP and Rustls TLS over a pinned socket.
pub enum PinnedStream {
    Plain(TokioIo<TcpStream>),
    Tls(Box<TokioIo<TlsStream<TcpStream>>>),
}

impl Read for PinnedStream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: ReadBufCursor<'_>,
    ) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Plain(inner) => Pin::new(inner).poll_read(cx, buf),
            Self::Tls(inner) => Pin::new(inner.as_mut()).poll_read(cx, buf),
        }
    }
}

impl Write for PinnedStream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            Self::Plain(inner) => Pin::new(inner).poll_write(cx, buf),
            Self::Tls(inner) => Pin::new(inner.as_mut()).poll_write(cx, buf),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Plain(inner) => Pin::new(inner).poll_flush(cx),
            Self::Tls(inner) => Pin::new(inner.as_mut()).poll_flush(cx),
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Plain(inner) => Pin::new(inner).poll_shutdown(cx),
            Self::Tls(inner) => Pin::new(inner.as_mut()).poll_shutdown(cx),
        }
    }
}

impl Connection for PinnedStream {
    fn connected(&self) -> Connected {
        let _ = (
            <TcpStream as AsyncRead>::poll_read,
            <TcpStream as AsyncWrite>::poll_write,
        );
        Connected::new()
    }
}

/// Hyper connector that ONLY dials literal numeric IP:port authorities (zero DNS lookups).
///
/// The caller always rewrites the request URI authority to the validated pinned IP:port
/// (preserving the original `Host` header). For HTTPS, endpoints must use a literal
/// numeric IP matching `cell_head_ip` and TLS verifies against `ServerName::from(ip)`.
#[derive(Clone)]
pub struct PinnedIpConnector {
    tls_connector: TlsConnector,
    connect_timeout: Duration,
    allow_loopback: bool,
}

impl PinnedIpConnector {
    pub fn new(connect_timeout: Duration, allow_loopback: bool) -> Self {
        let mut roots = rustls::RootCertStore::empty();
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        #[allow(deprecated)]
        let crypto_provider = Arc::new(rustls::crypto::ring::default_provider());
        let tls_cfg = ClientConfig::builder_with_provider(crypto_provider)
            .with_safe_default_protocol_versions()
            .expect("rustls default protocol versions")
            .with_root_certificates(roots)
            .with_no_client_auth();
        Self {
            tls_connector: TlsConnector::from(Arc::new(tls_cfg)),
            connect_timeout,
            allow_loopback,
        }
    }
}

impl Service<Uri> for PinnedIpConnector {
    type Response = PinnedStream;
    type Error = io::Error;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, dst: Uri) -> Self::Future {
        let tls = self.tls_connector.clone();
        let timeout = self.connect_timeout;
        let allow_loopback = self.allow_loopback;

        Box::pin(async move {
            let scheme = dst.scheme_str().unwrap_or("http");
            if scheme != "http" && scheme != "https" {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("unsupported upstream scheme: {scheme}"),
                ));
            }
            let host = dst.host().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "upstream URI missing host")
            })?;
            // Defense-in-depth: this connector NEVER performs DNS resolution.
            let raw_ip = parse_ip_str(host).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "pinned connector refuses non-numeric hostnames",
                )
            })?;
            let ip = normalize_ip(raw_ip);
            if !allow_loopback {
                checked_probe_address(ip)
                    .map_err(|e| io::Error::new(io::ErrorKind::PermissionDenied, e.to_string()))?;
            } else {
                match ip {
                    IpAddr::V4(v4)
                        if v4.is_unspecified()
                            || is_ipv4_this_network(v4)
                            || v4.is_link_local()
                            || v4.is_multicast()
                            || v4.is_broadcast() =>
                    {
                        return Err(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            "forbidden address in loopback mode",
                        ));
                    }
                    IpAddr::V6(v6)
                        if v6.is_unspecified() || is_ipv6_link_local(v6) || v6.is_multicast() =>
                    {
                        return Err(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            "forbidden IPv6 address in loopback mode",
                        ));
                    }
                    _ => {}
                }
            }
            let port = dst
                .port_u16()
                .unwrap_or(if scheme == "https" { 443 } else { 80 });
            let addr = SocketAddr::new(ip, port);

            let stream = tokio::time::timeout(timeout, TcpStream::connect(addr))
                .await
                .map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::TimedOut,
                        format!("timed out connecting to pinned upstream {addr}"),
                    )
                })??;
            let _ = stream.set_nodelay(true);

            if scheme == "https" {
                let server_name = ServerName::from(ip);
                let tls_stream = tokio::time::timeout(timeout, tls.connect(server_name, stream))
                    .await
                    .map_err(|_| {
                        io::Error::new(
                            io::ErrorKind::TimedOut,
                            format!("TLS handshake timed out for {addr}"),
                        )
                    })??;
                Ok(PinnedStream::Tls(Box::new(TokioIo::new(tls_stream))))
            } else {
                Ok(PinnedStream::Plain(TokioIo::new(stream)))
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_metadata_loopback_and_unpinned_private_by_default() {
        assert!(validate_and_pin_endpoint("http://169.254.169.254/latest", None, false).is_err());
        assert!(validate_and_pin_endpoint(
            "http://169.254.169.254/latest",
            Some("169.254.169.254"),
            false
        )
        .is_err());
        assert!(validate_and_pin_endpoint("http://169.254.169.254/latest", None, true).is_err());
        assert!(validate_and_pin_endpoint("http://127.0.0.1:8001", None, false).is_err());
        assert!(validate_and_pin_endpoint("http://[::1]:8001", None, false).is_err());
        assert!(validate_and_pin_endpoint("http://[::ffff:127.0.0.1]:8001", None, false).is_err());
        assert!(
            validate_and_pin_endpoint("http://[::ffff:169.254.169.254]:8001", None, false).is_err()
        );
        assert!(validate_and_pin_endpoint("http://10.0.0.5:8001", None, false).is_err());
        assert!(validate_and_pin_endpoint("http://192.168.1.5:8001", None, false).is_err());
        assert!(validate_and_pin_endpoint("http://172.16.0.5:8001", None, false).is_err());
        assert!(validate_and_pin_endpoint("http://evil.example:8001", None, false).is_err());
        assert!(
            validate_and_pin_endpoint("http://user:pass@198.51.100.10:8001", None, false).is_err()
        );
    }

    #[test]
    fn allows_pinned_cell_ip_and_rejects_mismatch() {
        let pinned_vpc =
            validate_and_pin_endpoint("http://10.0.0.10:8001", Some("10.0.0.10"), false).unwrap();
        assert_eq!(
            pinned_vpc.pinned_ip,
            IpAddr::V4(Ipv4Addr::new(10, 0, 0, 10))
        );
        assert_eq!(pinned_vpc.port, 8001);

        let pinned_doc =
            validate_and_pin_endpoint("http://198.51.100.10:8001", Some("198.51.100.10"), false)
                .unwrap();
        assert_eq!(
            pinned_doc.pinned_ip,
            IpAddr::V4(Ipv4Addr::new(198, 51, 100, 10))
        );

        let mismatch =
            validate_and_pin_endpoint("http://198.51.100.11:8001", Some("198.51.100.10"), false);
        assert_eq!(mismatch.unwrap_err().code, "pinned_ip_mismatch");

        let loopback_allowed =
            validate_and_pin_endpoint("http://127.0.0.1:9000", None, true).unwrap();
        assert_eq!(loopback_allowed.pinned_ip, IpAddr::V4(Ipv4Addr::LOCALHOST));
        assert_eq!(loopback_allowed.port, 9000);

        let loopback_mismatch =
            validate_and_pin_endpoint("http://198.51.100.99:8001", Some("127.0.0.1"), true);
        assert_eq!(loopback_mismatch.unwrap_err().code, "pinned_ip_mismatch");

        let https_hostname =
            validate_and_pin_endpoint("https://replica.example:8001", Some("198.51.100.10"), false);
        assert_eq!(https_hostname.unwrap_err().code, "non_ip_https_endpoint");

        let https_ip =
            validate_and_pin_endpoint("https://198.51.100.10:8443", Some("198.51.100.10"), false)
                .unwrap();
        assert_eq!(https_ip.scheme, "https");
        assert_eq!(
            https_ip.pinned_ip,
            IpAddr::V4(Ipv4Addr::new(198, 51, 100, 10))
        );
    }
}
