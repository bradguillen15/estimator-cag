# Gateway image (session 15): builds the React UI, then serves it with nginx, which also reverse-proxies the API to
# the internal `ai-service` and injects the service token. Build context is the repo root (pnpm workspace):
#   docker compose build gateway   (context: ., dockerfile: gateway/Dockerfile)

FROM node:24-alpine AS web-build
WORKDIR /repo
RUN corepack enable && corepack prepare pnpm@10.33.1 --activate
# HUSKY=0: the root `prepare` script installs git hooks, which make no sense (and fail) inside the image.
ENV HUSKY=0 CI=true

# Manifests first so a source edit does not invalidate the dependency layer.
COPY package.json pnpm-lock.yaml pnpm-workspace.yaml .npmrc ./
COPY scripts/only-pnpm.mjs scripts/only-pnpm.mjs
COPY web/package.json web/package.json
RUN pnpm install --frozen-lockfile

COPY web ./web
RUN pnpm --filter estimator-web build

FROM nginx:1.27-alpine
# The official image renders /etc/nginx/templates/*.template with envsubst at start. Only this variable is
# substituted, so nginx's own $variables (e.g. $uri) stay untouched.
ENV NGINX_ENVSUBST_FILTER=AI_SERVICE_TOKEN
COPY gateway/nginx.conf.template /etc/nginx/templates/default.conf.template
COPY --from=web-build /repo/web/dist /usr/share/nginx/html

EXPOSE 80
HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=5 \
  CMD ["wget", "-q", "-O", "/dev/null", "http://127.0.0.1/gateway-health"]
