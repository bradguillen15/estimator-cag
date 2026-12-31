# Deploy to one server (EC2)

One virtual machine, Docker Compose, and Caddy in front for HTTPS. **It is prepared but not deployed yet.** Creating the
machine costs money, and so does every estimate anyone runs on the public site.

```
internet :443 -> caddy (TLS, password) -> gateway (nginx: UI, adds X-Service-Token) -> ai-service -> estimator-postgres
                                                                                                 \-> redis
```

Only Caddy publishes ports. The app has no login, so Caddy asks for a password on everything except `GET /health`:
without it, anyone with the link could spend your LLM credit.

## Before you start

| What | Value | Why |
|---|---|---|
| Machine | Ubuntu 24.04, x86, 4 GB of RAM (`t3.medium`) | CI builds `linux/amd64` images |
| Disk | 30 GB or more | The default 8 GB fill up with the first images |
| Address | An Elastic IP, and a domain whose `A` record points to it | Let's Encrypt gives no certificates for `*.amazonaws.com` |
| Security group | Inbound 22 (only your IP if you can), 80, 443 | Docker-published ports bypass `ufw`, so this is the real outer door |
| Images | Published to GHCR by CI on `main` | The server never builds |

New GHCR packages are private. Make both public in their settings, or run `docker login ghcr.io` once on the server.

## Steps

1. **Prepare the server.**

   ```bash
   ssh ubuntu@$EC2_HOST 'bash -s' < deploy/bootstrap.sh
   ```

2. **Clone the repository**, then run the same script again to install the systemd unit.

   ```bash
   ssh ubuntu@$EC2_HOST 'git clone https://github.com/bradguillen15/estimator-cag.git /opt/estimator && bash /opt/estimator/deploy/bootstrap.sh'
   ```

3. **Create `/opt/estimator/.env`** from [`deploy/prod.env.example`](../deploy/prod.env.example) and run `chmod 600` on it.
   `IMAGE_TAG` is the SHA of a commit on `main` whose `image-*` jobs passed.

4. **Start it.** Check first that the domain resolves to the server (`dig +short <domain>`).

   ```bash
   sudo systemctl start estimator
   ```

5. **Copy the corpus**, so the embeddings are not paid twice. The restore replaces the server's database.

   ```bash
   bash scripts/deploy/dump_corpus.sh backups/corpus.dump          # on your machine, stack up
   scp backups/corpus.dump ubuntu@$EC2_HOST:/tmp/
   ssh ubuntu@$EC2_HOST 'cd /opt/estimator && COMPOSE_PROJECT_NAME=estimator bash scripts/deploy/restore_corpus.sh /tmp/corpus.dump --yes'
   ```

6. **Check it** from your machine. Free unless you add `--estimate`.

   ```bash
   SMOKE_USER=... SMOKE_PASSWORD=... python3 scripts/deploy/smoke_test.py --base-url https://<domain>
   ```

On the server, always set `COMPOSE_PROJECT_NAME=estimator` when you run compose by hand. The volume names depend on it.

## Continuous deployment

Once the manual deploy works, add these in the GitHub repository settings:

| Kind | Name | Value |
|---|---|---|
| Variable | `CD_ENABLED` | `true` (without it the `deploy` job is skipped) |
| Variable | `APP_DOMAIN` | The domain |
| Secret | `EC2_HOST`, `EC2_USER`, `EC2_SSH_KEY` | Address, user and private key |
| Secret | `EC2_KNOWN_HOSTS` | Output of `ssh-keyscan <host>`, compared once with the server's own key |
| Secret | `SMOKE_USER`, `SMOKE_PASSWORD` | The site's password, for the smoke test |

Each push to `main` then runs the tests, builds and publishes both images, deploys that commit and runs the smoke test.

## Roll back

```bash
ssh ubuntu@$EC2_HOST 'bash /opt/estimator/scripts/deploy/remote_deploy.sh <previous-sha>'
```

It changes the images, not the database: Alembic migrations are not undone. Conversations live in memory and are lost in
every deploy.
