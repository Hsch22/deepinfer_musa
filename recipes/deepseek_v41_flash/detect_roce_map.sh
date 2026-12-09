#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Dynamically discover compute-rail RoCEv2 HCAs on an MTT S5000 host, excluding
# out-of-band / storage NICs (configurable via DEEPINFER_ROCE_SUBNET_REGEX).
set -euo pipefail

SUBNET_REGEX="${DEEPINFER_ROCE_SUBNET_REGEX:-^172\.[1-9]1\.}"

python3 - "${SUBNET_REGEX}" <<'PY'
import pathlib, re, subprocess, sys

regex = re.compile(sys.argv[1])
ib_root = pathlib.Path("/sys/class/infiniband")
if not ib_root.exists():
    print("")
    sys.exit(0)

# Map Linux netdev -> IPv4 addresses
ip_out = subprocess.check_output(["ip", "-o", "-4", "addr", "show"], text=True, stderr=subprocess.DEVNULL)
netdev_ips: dict[str, list[str]] = {}
for line in ip_out.splitlines():
    parts = line.split()
    if len(parts) >= 4:
        netdev_ips.setdefault(parts[1], []).append(parts[3].split("/")[0])

hcas: list[tuple[int, str]] = []
for dev_dir in sorted(ib_root.iterdir()):
    net_dir = dev_dir / "device/net"
    if not net_dir.exists():
        continue
    matched = False
    for nd in net_dir.iterdir():
        for ip in netdev_ips.get(nd.name, []):
            if regex.search(ip):
                matched = True
                break
        if matched:
            break
    if matched:
        m = re.search(r"(\d+)$", dev_dir.name)
        hcas.append((int(m.group(1)) if m else 999, dev_dir.name))

hcas.sort()
print(",".join(name for _, name in hcas))
PY
