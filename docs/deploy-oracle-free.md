# Deploying Troll Radar for $0 on Oracle Cloud Always Free

One small ARM virtual machine runs the whole stack: Redpanda, Redis, PostgreSQL, the
ingestor, scorer and checker, the web app, Caddy for HTTPS, and Prometheus with Grafana.
Everything fits inside Oracle's Always Free allowance, so the bill stays at $0.00.

What ends up public: the web app, over HTTPS. Everything else stays private. Redpanda, Redis
and PostgreSQL publish no ports at all. Prometheus and Grafana listen only on the VM's
loopback address, so you reach them through an SSH tunnel. Caddy answers `/metrics` with
403, and Prometheus reads metrics over the private Docker network instead.

## 1. Create the VM

Oracle Cloud Console > Compute > Instances > Create instance.

| Setting | Value |
|---|---|
| Image | Canonical Ubuntu 24.04 Minimal (aarch64) |
| Shape | `VM.Standard.A1.Flex` (Ampere ARM) |
| Size | 2 OCPU / 12 GB RAM, or 4 OCPU / 24 GB RAM |
| Boot volume | 50 GB |
| Public IP | Assign a public IPv4 address |
| SSH key | Upload your public key (`~/.ssh/id_ed25519.pub`) |

The free allowance is 4 OCPU, 24 GB of RAM and 200 GB of block storage in total across all
A1 VMs, so either size above is free as long as it is your only A1 VM. 2 OCPU / 12 GB is
plenty; the stack's memory caps add up to about 9 GB.

If creation fails with "Out of capacity", pick another availability domain or try again
later. Free A1 capacity comes and goes.

Oracle may reclaim an Always Free VM that sits idle for 7 days (CPU, network and, on A1,
memory all under 20%). The stack runs all the time and keeps several GB of memory in use, so
this should not happen, but check the instance is still there now and then.

## 2. Open the firewall in the VCN

Networking > Virtual cloud networks > your VCN > Security Lists > Default Security List >
Add Ingress Rules:

| Source CIDR | Protocol | Destination port | Why |
|---|---|---|---|
| `0.0.0.0/0` | TCP | 80 | HTTP, and Let's Encrypt's certificate check |
| `0.0.0.0/0` | TCP | 443 | HTTPS |
| `<your-ip>/32` | TCP | 22 | SSH from your machine only |

The default list already has an SSH rule from `0.0.0.0/0`. Edit it down to your own IP
(find it with `curl -4 ifconfig.me`). Do not add rules for 3000, 9090, 5432, 6379 or 9092.

## 3. Pick a hostname

HTTPS needs a hostname, not a bare IP. Two options:

- **Free, nothing to buy:** `<public-ip>.sslip.io`. For VM `203.0.113.7`, use
  `203.0.113.7.sslip.io`. sslip.io answers DNS for any name that contains an IP with that
  IP, so it works right away.
- **Your own domain:** add an `A` record pointing at the VM's public IP, wait for it to
  resolve (`dig +short radar.example.com`), then use that name.

Caddy fetches and renews the Let's Encrypt certificate itself. Skip the hostname and you get
plain HTTP on the IP.

## 4. Three commands

From the `troll-radar` folder on your machine, with `data/model.json` already trained:

```bash
# 1. Prepare the VM: Docker, firewall rules, /opt/troll-radar
scp deploy/setup-vps.sh ubuntu@203.0.113.7:~ && ssh ubuntu@203.0.113.7 bash setup-vps.sh

# 2. Copy the code and model, create secrets, build and start everything
./deploy/deploy.sh ubuntu@203.0.113.7 203.0.113.7.sslip.io

# 3. Open Grafana privately through an SSH tunnel, then visit http://localhost:3000
ssh -N -L 3000:127.0.0.1:3000 ubuntu@203.0.113.7
```

What `deploy.sh` does:

- Copies the repo to `/opt/troll-radar` with `rsync`. Training data, `.git`, `.venv` and your
  local `.env` stay on your machine; only `data/model.json` from `data/` goes up.
- The first time only, writes `/opt/troll-radar/.env` on the VM with random passwords for
  PostgreSQL and Grafana (`openssl rand -hex 24`, file mode 600). Later deploys keep it. Add
  `TROLLRADAR_CONTACT=you@example.com` to that `.env` so live Wikimedia requests include your
  contact address.
- Builds the image on the VM and runs
  `docker compose -f docker-compose.prod.yml up -d --build --wait`, which returns only once
  every service passes its health check.
- Calls `/api/health` through the public URL and checks `/metrics` is blocked.

The Grafana login is `admin` with the password from the VM's `.env`:
`ssh ubuntu@203.0.113.7 "grep GRAFANA /opt/troll-radar/.env"`.

To redeploy after a code change, run step 2 again. Data and passwords survive.

Useful commands on the VM, from `/opt/troll-radar`:

```bash
docker compose -f docker-compose.prod.yml ps
docker compose -f docker-compose.prod.yml logs -f --tail 100 scorer
```

## 5. Make billing impossible to miss

An Always Free account that was never upgraded cannot be charged at all. If you upgraded to
Pay As You Go (it often makes A1 capacity easier to get), add a budget alert so any charge
shows up within a day:

1. Billing & Cost Management > Budgets > Create Budget.
2. Target: your root compartment. Monthly amount: `1` (USD).
3. Alert rule: Actual spend, threshold 1% of the budget, your email.

The budget only alerts; it does not stop anything. If the email ever arrives, check Cost
Analysis for what is billed and delete it.

## 6. After 14 or more days: collect the live results

Export the live numbers while the stack is still running. On the VM:

```bash
cd /opt/troll-radar
./deploy/teardown.sh --export-facts
```

This runs `python -m trollradar.live.report_live` in a one-off copy of the `web` container
and writes `facts/m4-live.json`. It then asks before deleting anything: answer anything but
`yes` to keep the stack running.

Back on your machine:

```bash
scp ubuntu@203.0.113.7:/opt/troll-radar/facts/m4-live.json facts/
uv run python -m trollradar.facts      # regenerates FACTS.md
```

Later deploys never overwrite or delete `facts/m4-live.json` on the VM.

## 7. Tear down (optional)

```bash
ssh -t ubuntu@203.0.113.7 'cd /opt/troll-radar && ./deploy/teardown.sh'
```

This runs `docker compose -f docker-compose.prod.yml down -v`, which deletes the containers
and every data volume (PostgreSQL, Redis, Redpanda, Prometheus, Grafana). It asks you to type
`yes` first; `--yes` skips the question. It then prints the steps to terminate the VM in the
Oracle console, which also frees its boot volume.

## Trying the production stack locally

The same file runs on a Mac. Ports 80 and 443 usually need root there, so move them:

```bash
TROLLRADAR_HTTP_PORT=8080 TROLLRADAR_HTTPS_PORT=8443 \
  docker compose -f docker-compose.prod.yml up -d --build --wait
curl http://localhost:8080/api/health
```

Your `.env` must set `TROLLRADAR_POSTGRES_PASSWORD` and `TROLLRADAR_GRAFANA_ADMIN_PASSWORD`;
Compose refuses to start without them. The production stack uses its own Compose project
(`troll-radar-prod`) and volumes, so it never touches the development stack's data. Stop the
development monitoring profile first, since both bind ports 3000 and 9090.
