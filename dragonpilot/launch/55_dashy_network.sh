# dp - C4/AGNOS may apply an inbound firewall that otherwise blocks Dashy.

enable_dashy_network() {
  for tool in iptables ip6tables; do
    if command -v "$tool" >/dev/null 2>&1; then
      sudo "$tool" -C INPUT -p tcp --dport 5088 -j ACCEPT 2>/dev/null ||
        sudo "$tool" -I INPUT 1 -p tcp --dport 5088 -j ACCEPT
    fi
  done
}

DP_LAUNCH_HOOKS="$DP_LAUNCH_HOOKS enable_dashy_network"
