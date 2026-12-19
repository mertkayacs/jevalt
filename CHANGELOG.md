# Changelog

## [0.3.1](https://github.com/mertkayacs/jevalt/compare/v0.3.0...v0.3.1) (2026-12-19)


### Documentation

* **api:** document timing_ms, reasoning_mode and reasoned_fields ([#45](https://github.com/mertkayacs/jevalt/issues/45)) ([bfab1eb](https://github.com/mertkayacs/jevalt/commit/bfab1eb5d92e84149c7712c91d4239d57d2c96a2))
* **contributing:** welcome big pull requests ([0b6efce](https://github.com/mertkayacs/jevalt/commit/0b6efceff9dc707981370b0aa2de07c09ffd26e5))

## [0.3.0](https://github.com/mertkayacs/jevalt/compare/v0.2.0...v0.3.0) (2026-12-17)


### Features

* **cli:** add JSON Lines batch input to ask ([#30](https://github.com/mertkayacs/jevalt/issues/30)) ([338ac12](https://github.com/mertkayacs/jevalt/commit/338ac12ea7278f092794cd5128388ab931f31dc8)), closes [#27](https://github.com/mertkayacs/jevalt/issues/27)


### Bug Fixes

* **server:** reject non-object JSON bodies ([#24](https://github.com/mertkayacs/jevalt/issues/24)) ([f40666f](https://github.com/mertkayacs/jevalt/commit/f40666f7a2c73ca9f9e8b7a0b33ae3fa1f33c4cb))


### Documentation

* **readme:** add a live downloads badge from the reach-totals feed ([#34](https://github.com/mertkayacs/jevalt/issues/34)) ([25df031](https://github.com/mertkayacs/jevalt/commit/25df0317bf4e01d1996d9b46fdb8d890129c2f99))
* **readme:** add sponsorship section ([6cd3ce5](https://github.com/mertkayacs/jevalt/commit/6cd3ce502241633d1fa4693922538f1e3cf4c31a))
* **readme:** break downloads down by platform ([#35](https://github.com/mertkayacs/jevalt/issues/35)) ([fdbd62e](https://github.com/mertkayacs/jevalt/commit/fdbd62e9b3fd66309794aedfbb83d8b504aeb831))
* **readme:** describe the lab as an international lab based in Türkiye ([82061ec](https://github.com/mertkayacs/jevalt/commit/82061ec57f5ae0789f1726630661f1a8f83b5e3d))
* **readme:** keep the downloads total next to the stars badge ([#36](https://github.com/mertkayacs/jevalt/issues/36)) ([0d5e694](https://github.com/mertkayacs/jevalt/commit/0d5e6949c53c953a7dce1559c137a9092108bba9))
* **readme:** say the lab is based in Türkiye ([33eddb9](https://github.com/mertkayacs/jevalt/commit/33eddb9fb9ec973175916b5c33a871d423c53c70))
* **readme:** shorten sponsorship note ([4eb848f](https://github.com/mertkayacs/jevalt/commit/4eb848f5e6e063b3daf74791e5e94f2edeab7a89))
* **site:** open links that leave the documentation in a new tab ([#31](https://github.com/mertkayacs/jevalt/issues/31)) ([334cb69](https://github.com/mertkayacs/jevalt/commit/334cb69242ce220869d54f7777606ac24ad50401))

## [0.2.0](https://github.com/mertkayacs/jevalt/compare/v0.1.0...v0.2.0) (2026-12-14)


### Features

* **cli:** add --max-reasoning-tokens to serve and ask ([#29](https://github.com/mertkayacs/jevalt/issues/29)) ([a328015](https://github.com/mertkayacs/jevalt/commit/a328015281c8182604aabe09e66f39a20b8ba3f5)), closes [#28](https://github.com/mertkayacs/jevalt/issues/28)


### Bug Fixes

* **cli:** do not apply the default model's calibration to a local gguf file ([#11](https://github.com/mertkayacs/jevalt/issues/11)) ([8057683](https://github.com/mertkayacs/jevalt/commit/8057683936f8c1fd4e802e498d552a2a53ce0a48)), closes [#8](https://github.com/mertkayacs/jevalt/issues/8)
* **cli:** validate the ask request before loading the model ([#20](https://github.com/mertkayacs/jevalt/issues/20)) ([f6f56c7](https://github.com/mertkayacs/jevalt/commit/f6f56c7cbdb56ad69d8828fb4a461f08641c6614)), closes [#9](https://github.com/mertkayacs/jevalt/issues/9)
* **engine:** reject non-boolean abstain requests ([#18](https://github.com/mertkayacs/jevalt/issues/18)) ([df80cc3](https://github.com/mertkayacs/jevalt/commit/df80cc3f3c1a0465fda78edd0d15e7299b3d0c32)), closes [#16](https://github.com/mertkayacs/jevalt/issues/16)
* **engine:** validate conformal coverage requests ([#19](https://github.com/mertkayacs/jevalt/issues/19)) ([b6a8c93](https://github.com/mertkayacs/jevalt/commit/b6a8c93100565985103c63a8b9d9d5e619257ad8)), closes [#15](https://github.com/mertkayacs/jevalt/issues/15)


### Documentation

* add contributor guide and issue forms ([141393d](https://github.com/mertkayacs/jevalt/commit/141393d07b11d97933ac91598d9d1553e1630377))
* add the Google Search Console verification file ([70c4d79](https://github.com/mertkayacs/jevalt/commit/70c4d793db67bab65fad24f8a2b89f13c7ba6902))
* **brand:** add the logo kit ([832bf53](https://github.com/mertkayacs/jevalt/commit/832bf53ccb5b28304869a92fa05fcc1283a523b5))
* **brand:** use the new JevAlt logo kit ([5b6389d](https://github.com/mertkayacs/jevalt/commit/5b6389d9bd61c388efc71c1986772b9064aab73c))
* **contributing:** explain how to claim an issue ([#25](https://github.com/mertkayacs/jevalt/issues/25)) ([a58bf70](https://github.com/mertkayacs/jevalt/commit/a58bf70fc6d68ad585bf623fc3266c68191000c2))
* plainer README for first-time visitors ([fdcdf8f](https://github.com/mertkayacs/jevalt/commit/fdcdf8f2b43c5c31266d1f14daa7a38a4287b7fb))
* **platforms:** refresh jevalt media and publication docs ([1c9bea8](https://github.com/mertkayacs/jevalt/commit/1c9bea89e1e3a9e454a67294d66bc6974e4b76a6))
* **platforms:** remove option-order claims and recount live tests ([14d4b29](https://github.com/mertkayacs/jevalt/commit/14d4b293dd1494ac1cdc8a298a9d6e800c1db499))
* **readme:** add CI badge, good first issue pointer and cross-links ([e11499f](https://github.com/mertkayacs/jevalt/commit/e11499fa7783c29e278768f87c5337771449a4fb))
* **readme:** add open source banner ([e42f5e9](https://github.com/mertkayacs/jevalt/commit/e42f5e90aeaeb994cb77c4c04a6e388213909ca1))
* **readme:** bring back the Emberwick hero and the accuracy chart, add the Eschatia Labs mark ([a33a4c1](https://github.com/mertkayacs/jevalt/commit/a33a4c15388bf5cc3f4f2277ec56f2b8d31f86d7))
* **readme:** plain wording, restore details ([ff6dde5](https://github.com/mertkayacs/jevalt/commit/ff6dde50e0449e32c61694be04c00b04cd84acc9))
* **readme:** rebuild the readme in the new format ([834e211](https://github.com/mertkayacs/jevalt/commit/834e211887a855511a21349ea9f669b810b12cdd))
* **readme:** sharpen description, add faq and citation ([20c60b5](https://github.com/mertkayacs/jevalt/commit/20c60b55ca770d54924854d6fce4b42e3f08af3b))
* **readme:** show contributor avatars under the intro ([8e8b477](https://github.com/mertkayacs/jevalt/commit/8e8b4777729aa734c9516f335466b7acd007e020))
* **readme:** show the lab mark in its dark-ground version on dark themes ([4c117d6](https://github.com/mertkayacs/jevalt/commit/4c117d67ecc151c8788af4f2a4841f1635be4349))
* **readme:** use sharp media ([1d0d1a6](https://github.com/mertkayacs/jevalt/commit/1d0d1a6aa9230080321edea8f7716c5a833e080f))
* **security:** add a security policy ([1857821](https://github.com/mertkayacs/jevalt/commit/185782123a577f0e21288ec132672469333452b7))
* **site:** add page metadata ([3ba3590](https://github.com/mertkayacs/jevalt/commit/3ba35908a27b41d679932370f7f3baa2c830b2e1))
* **site:** exclude repository notes ([b91599a](https://github.com/mertkayacs/jevalt/commit/b91599a0a61786b63b68dafa2716f7b4df88a217))
* **site:** preserve image display sizes ([a3f7012](https://github.com/mertkayacs/jevalt/commit/a3f701250690e4ea2205f96c2403c11cec54616a))
* **site:** render collapsed test results ([92c5771](https://github.com/mertkayacs/jevalt/commit/92c5771408ece1e6fdd4695b259b09bd7495bad6))
* **site:** set image dimensions ([136e54f](https://github.com/mertkayacs/jevalt/commit/136e54ff531188a14bccae89d5b94a35d1545ebc))
