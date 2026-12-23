FROM node:22-slim AS build
WORKDIR /app
COPY package.json package-lock.json tsconfig.json ./
COPY src ./src
# --ignore-scripts: sharp ships prebuilt @img/* binaries via optional
# dependencies; its install-check script is flaky in clean containers and
# the prebuilt binary loads without it. Runtime needs no network or GPU.
RUN npm ci --ignore-scripts && npm run build && npm prune --omit=dev --ignore-scripts

FROM node:22-slim
WORKDIR /app
COPY package.json ./
COPY --from=build /app/node_modules ./node_modules
COPY --from=build /app/dist ./dist
CMD ["node", "dist/order.js", "/frames"]
