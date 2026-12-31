# Changelog

## [0.5.0](https://github.com/mertkayacs/jevalt/compare/v0.4.0...v0.5.0) (2026-12-31)


### Features

* **cli:** add --output to ask ([#101](https://github.com/mertkayacs/jevalt/issues/101)) ([4353cc2](https://github.com/mertkayacs/jevalt/commit/4353cc211d944e6b40a319418590dac6715b3cd5))


### Bug Fixes

* **cli:** name the missing extra before loading a model ([#97](https://github.com/mertkayacs/jevalt/issues/97)) ([0bb8644](https://github.com/mertkayacs/jevalt/commit/0bb86440a88473149ca31ce83109bb0dc5ff7d5a))
* **cli:** warn when the hf backend ignores gguf options ([#112](https://github.com/mertkayacs/jevalt/issues/112)) ([ec091d2](https://github.com/mertkayacs/jevalt/commit/ec091d25de12e93f74c39f935267fa9bc426ac07))


### Documentation

* describe the health and model list endpoints ([#106](https://github.com/mertkayacs/jevalt/issues/106)) ([ebe5f62](https://github.com/mertkayacs/jevalt/commit/ebe5f624051a226cb59aeb1faa20679547506989)), closes [#103](https://github.com/mertkayacs/jevalt/issues/103)
* language detection reads state and questions ([#91](https://github.com/mertkayacs/jevalt/issues/91)) ([2fff758](https://github.com/mertkayacs/jevalt/commit/2fff758d6080a15697c0ba40723c0b6fcc829229))
* use the measured 4k context in the quick start ([#107](https://github.com/mertkayacs/jevalt/issues/107)) ([285ea09](https://github.com/mertkayacs/jevalt/commit/285ea0972e6daf3c7f4c1c443ceff6057a17ab39)), closes [#104](https://github.com/mertkayacs/jevalt/issues/104)

## [0.4.0](https://github.com/mertkayacs/jevalt/compare/v0.3.0...v0.4.0) (2026-12-26)


### Features

* add --revision option to pin Hub downloads ([#48](https://github.com/mertkayacs/jevalt/issues/48)) ([454f499](https://github.com/mertkayacs/jevalt/commit/454f499b56f9a32990d3c71a9480cdd53c7a564f))
* **cli:** add --compact to single-request ask ([#50](https://github.com/mertkayacs/jevalt/issues/50)) ([b2c57c8](https://github.com/mertkayacs/jevalt/commit/b2c57c858321c939e8489017fe9245248990a052))
* **cli:** expose GGUF batch size and GPU layers ([#51](https://github.com/mertkayacs/jevalt/issues/51)) ([9c53993](https://github.com/mertkayacs/jevalt/commit/9c53993847704278557bd5c284236bbdc35d3fae))
* **cli:** let --model-name set the reported model name ([#87](https://github.com/mertkayacs/jevalt/issues/87)) ([bf703aa](https://github.com/mertkayacs/jevalt/commit/bf703aa7382a6f49c43f6fc9816d238b5315f198))


### Bug Fixes

* 71: Keep the README citation version in sync with package metadata ([#72](https://github.com/mertkayacs/jevalt/issues/72)) ([371a33b](https://github.com/mertkayacs/jevalt/commit/371a33b0458275d972c80fc5046ff573137b67a9))
* **cli:** refuse serve ports outside 1 to 65535 before the model loads ([#46](https://github.com/mertkayacs/jevalt/issues/46)) ([a5a2043](https://github.com/mertkayacs/jevalt/commit/a5a204386d6069c34e03f0a0a5ab740b2ecae1d5))
* **cli:** report Hub model and calibration failures with their causes ([#67](https://github.com/mertkayacs/jevalt/issues/67)) ([72cc9e4](https://github.com/mertkayacs/jevalt/commit/72cc9e4fee238c42395c65fc37abc8cd79b732bb))
* **cli:** report rejected single requests without a traceback ([#63](https://github.com/mertkayacs/jevalt/issues/63)) ([d24b93f](https://github.com/mertkayacs/jevalt/commit/d24b93f84951ee6048852d5bc677f40504c0ab56))
* **cli:** use the full model repository for the hf backend ([#47](https://github.com/mertkayacs/jevalt/issues/47)) ([d990799](https://github.com/mertkayacs/jevalt/commit/d990799672b97dd899b8e1ffcf77abfe6102f622))
* **engine:** accept reasoning traces that contain the decision marker ([#78](https://github.com/mertkayacs/jevalt/issues/78)) ([6e42e0b](https://github.com/mertkayacs/jevalt/commit/6e42e0bf05e72717669197b48a296a82237b717e))
* **engine:** detect uppercase Turkish text ([#85](https://github.com/mertkayacs/jevalt/issues/85)) ([1a74f44](https://github.com/mertkayacs/jevalt/commit/1a74f44d6fb586ce5e49d7a2924ee48526f26425)), closes [#83](https://github.com/mertkayacs/jevalt/issues/83)
* **engine:** keep unknown as a regular option without abstention ([#80](https://github.com/mertkayacs/jevalt/issues/80)) ([e47de81](https://github.com/mertkayacs/jevalt/commit/e47de811e8fa55afec184284449d4d0ea6d2b421))
* **engine:** return a conformal set when coverage is zero ([#56](https://github.com/mertkayacs/jevalt/issues/56)) ([9962f6e](https://github.com/mertkayacs/jevalt/commit/9962f6ed8cb6f694fd41f54eb42b416b7a79e529))
* **engine:** return conformal sets for Noul answers ([#92](https://github.com/mertkayacs/jevalt/issues/92)) ([7a4567f](https://github.com/mertkayacs/jevalt/commit/7a4567f878a84be16f9604d7f110e39b7aecd2a7))
* **gguf:** stop when llama.cpp cannot create a context ([#86](https://github.com/mertkayacs/jevalt/issues/86)) ([156a8a6](https://github.com/mertkayacs/jevalt/commit/156a8a63a83cab3845a399616a4e265458d3169c))
* **llamacpp:** keep reasoning inside the context window ([#93](https://github.com/mertkayacs/jevalt/issues/93)) ([463e518](https://github.com/mertkayacs/jevalt/commit/463e518ee61ea74f37473e1a33ecead9c3518002))
* **llamacpp:** retry token pieces longer than 64 bytes ([#77](https://github.com/mertkayacs/jevalt/issues/77)) ([4d15269](https://github.com/mertkayacs/jevalt/commit/4d15269de3891de76f7af3bae2b4fcfeba1a255a))
* point model and dataset references at the eschatia labs repositories ([#81](https://github.com/mertkayacs/jevalt/issues/81)) ([5cc4187](https://github.com/mertkayacs/jevalt/commit/5cc418758b0645255834e54039f9e62c3bd74bf8))
* **server:** keep the server responsive during inference ([#59](https://github.com/mertkayacs/jevalt/issues/59)) ([5923597](https://github.com/mertkayacs/jevalt/commit/5923597319bafc9d28107066f64aad4dfdf330c7))
* **server:** report the package version in OpenAPI metadata ([#66](https://github.com/mertkayacs/jevalt/issues/66)) ([63df092](https://github.com/mertkayacs/jevalt/commit/63df092887bd212221bda93107e585a8f67ab574))


### Performance Improvements

* **engine:** skip the discarded scoring pass in reasoning-on mode ([#57](https://github.com/mertkayacs/jevalt/issues/57)) ([0b93b73](https://github.com/mertkayacs/jevalt/commit/0b93b7334e0e8c135219415cde48af0557b3b17b))


### Documentation

* **api:** document timing_ms, reasoning_mode and reasoned_fields ([#45](https://github.com/mertkayacs/jevalt/issues/45)) ([bfab1eb](https://github.com/mertkayacs/jevalt/commit/bfab1eb5d92e84149c7712c91d4239d57d2c96a2))
* **api:** explain named Score levels and their positions ([#82](https://github.com/mertkayacs/jevalt/issues/82)) ([410695e](https://github.com/mertkayacs/jevalt/commit/410695e535ed6eee4bdfb81f5e2a012775552014))
* **contributing:** welcome big pull requests ([0b6efce](https://github.com/mertkayacs/jevalt/commit/0b6efceff9dc707981370b0aa2de07c09ffd26e5))
* document abstention's 61-choice limit ([#58](https://github.com/mertkayacs/jevalt/issues/58)) ([5c227ca](https://github.com/mertkayacs/jevalt/commit/5c227cab4494ddff465fd036d1c101a1d75fc65c))
* **site:** add structured data, social cards and page dates ([f1ec2c0](https://github.com/mertkayacs/jevalt/commit/f1ec2c06f6e52a62164961e7f8456d1a76d49eeb))
* use the current role title ([733a318](https://github.com/mertkayacs/jevalt/commit/733a318e2f06395221e2dd437e4bf29fa9c3c180))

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
