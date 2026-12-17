# VPN Troubleshooting SOP (sample)

If Tailscale hangs during login while another VPN client is active, disconnect the other VPN,
authenticate Tailscale, then reconnect the VPN with the subnet 100.64.0.0/10 added to its allowlist.
