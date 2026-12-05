# Vendored third-party code

Served locally by `web/server.py`; nothing is loaded from a CDN at runtime.

## three.js

- Name: three (https://threejs.org)
- Version: 0.187.0 (r187)
- Source: npm tarball https://registry.npmjs.org/three/-/three-0.187.0.tgz
  (integrity `sha512-Qiu7R+Cmh8CstZsY1uJOSWnVlfo7ZtNLV7mF8Jltk3LB3AtDu9cRZlcnRKkAk8Y4z6KKw35z7Y7Urd7jWY8etA==`)
- Files: `three/three.module.js` and `three/three.core.js`, copied unmodified from `package/build/`
  (the npm package ships no minified build; `three.module.js` imports `./three.core.js`).
- License: MIT, see `three/LICENSE`.
- Used by: `web/orb3d.js` through the import map in `web/index.html` (`"three"`).
  No addons are vendored: the glow is drawn with additive point sprites, lines and ribbons instead of a bloom pass.
