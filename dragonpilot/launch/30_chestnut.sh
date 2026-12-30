# dp - aux USB device support on tici/tizi.
#
# chestnut enumerates on the aux USB-C port (a600000.ssusb - see usb.py's
# PRIMARY_USB_CONTROLLER and chestnut/flash.py's PM_PATHS), which boots in OTG idle
# ("none") on tici. The only thing that ever switches it to host is set_aux_panda in
# 10_tici_hw.sh, and that (a) runs only on F4/DOS and (b) reverts to "none" when no
# second panda shows up - so on TRES a chestnut is never enumerated, usbgpu_present()
# stays false, and the whole eGPU path is dead. mici does not need this: its port is
# not OTG-shared.
#
# Runs at 30_ so set_aux_panda (10_) has had its turn at the port. tici-only on purpose:
# mici's port is not OTG-shared, and tizi has not been looked at.

set_chestnut_hw() {
  grep -q "tici" /sys/firmware/devicetree/base/model 2>/dev/null || return 0

  local mode="/sys/devices/platform/soc/a600000.ssusb/mode"
  [ -e "$mode" ] || return 0

  local display_mode
  display_mode=$(cat /data/params/d/dp_ui_display_mode 2>/dev/null)

  # If a TURZX model is selected, keep the shared OTG port in host mode
  # after startup so devices can enumerate and survive later hotplug.
  if [ "$display_mode" = "5" ] || [ "$display_mode" = "6" ]; then
    echo "Selected aux USB device; keeping USB-C port in host mode"
    echo host | sudo tee "$mode" >/dev/null 2>&1
    fix_panda_usb_perms
    for _ in $(seq 1 10); do
      sleep 0.5
      fix_panda_usb_perms
      if lsusb 2>/dev/null | grep -qiE \
        'add1:0001|3801:0001|add1:0002|174c:2464|174c:2463|1cbe:0092|1cbe:0123'; then
        return 0
      fi
    done

    # Do not disturb a normal enumeration. Recover only an attached cable whose
    # host role stayed empty, otherwise both TURZX and Chestnut are invisible.
    local cc_orientation="/sys/class/power_supply/usb/typec_cc_orientation"
    local cable_connected=0
    [ -r "$cc_orientation" ] && [ "$(cat "$cc_orientation" 2>/dev/null)" != "0" ] && cable_connected=1
    [ "$(cat /sys/class/power_supply/usb/online 2>/dev/null)" = "1" ] && cable_connected=1
    local pd_reset="/sys/class/usbpd/usbpd0/hard_reset"
    if [ "$cable_connected" = "1" ] && [ -e "$pd_reset" ]; then
      echo "Aux cable detected without USB devices; recovering USB-PD host role once"
      echo 1 | sudo timeout -k 1s 5s tee "$pd_reset" >/dev/null 2>&1 || true
      sleep 2
      echo none | sudo tee "$mode" >/dev/null 2>&1
      sleep 1
      echo host | sudo tee "$mode" >/dev/null 2>&1
    fi
    return 0
  fi

  [ "$(cat "$mode" 2>/dev/null)" = "host" ] && return 0

  echo "Checking for chestnut or TURZX (switching USB-C port to host mode)..."
  echo host | sudo tee "$mode" >/dev/null 2>&1

  # CHESTNUT_USB_IDS plus the ASM ROM-bootloader ids an unflashed board shows as;
  # hardwared's Chestnut class flashes it offroad once it is visible.
  for _ in $(seq 1 8); do
    sleep 0.5
    fix_panda_usb_perms
    if lsusb 2>/dev/null | grep -qiE \
      'add1:0001|3801:0001|174c:2464|174c:2463|1cbe:0092|1cbe:0123'; then
      echo "aux USB device detected (USB host mode kept)"
      if lsusb 2>/dev/null | grep -qiE 'add1:0001|3801:0001|174c:2464|174c:2463'; then
        export CHESTNUT_HW=1
      fi
      return 0
    fi
  done

  # Nothing there: hand the port back so it still works as a USB device (PC connect).
  echo "no chestnut found; reverting USB-C port to device mode"
  echo none | sudo tee "$mode" >/dev/null 2>&1
}
DP_LAUNCH_HOOKS="$DP_LAUNCH_HOOKS set_chestnut_hw"
