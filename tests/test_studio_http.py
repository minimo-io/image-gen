import http.client
import base64
import json
import sys
import tempfile
import threading
import types
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import studio
from studio_db import StudioStore


class StudioHttpTests(unittest.TestCase):
    def test_complete_png_after_runner_error_is_recognized_as_saved_output(self):
        output = Path(self.temp.name) / "saved.png"
        output.write_bytes(
            b"\x89PNG\r\n\x1a\n"
            + b"\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        self.assertTrue(studio.generated_png_is_complete(output))
        output.write_bytes(b"\x89PNG\r\n\x1a\npartial")
        self.assertFalse(studio.generated_png_is_complete(output))

    def test_lightbox_controls_stay_icon_only_and_extra_actions_use_modal(self):
        self.assertIn('id="lb-favorite" class="lb-image-action"', studio.PAGE)
        self.assertNotIn('id="lb-favorite-count"', studio.PAGE)
        self.assertNotIn("favorite?'Remove from favorites':'Add to favorites')+'</span>'", studio.PAGE)
        self.assertIn('id="lb-actions-modal"', studio.PAGE)
        self.assertIn('class="lb-actions-trigger" type="button"', studio.PAGE)
        self.assertIn(">⋮</button>", studio.PAGE)
        self.assertIn(".lb-actions-trigger{display:grid;place-items:center;width:44px;height:44px", studio.PAGE)
        self.assertIn("openStudioModal($('lb-actions-modal'))", studio.PAGE)
        self.assertIn("if(event.target===$('lb-actions-modal'))closeStudioModal($('lb-actions-modal'))", studio.PAGE)
        self.assertIn("@media(max-width:700px)", studio.PAGE)
        self.assertIn("#lb-actions-modal{position:fixed;inset:auto 0 0", studio.PAGE)
        self.assertIn(".lb-image-actions{position:absolute;top:14px;right:14px", studio.PAGE)

    def test_lightbox_information_and_reveal_gestures(self):
        self.assertIn("#lightbox.show-info figure,#lightbox.show-info .lb-nav{display:none}", studio.PAGE)
        self.assertIn("function bindNsfwRevealGesture", studio.PAGE)
        self.assertIn("event.pointerType==='touch'", studio.PAGE)
        self.assertIn("now-previous.at<=420", studio.PAGE)
        self.assertIn("prefers-reduced-motion:reduce", studio.PAGE)
        self.assertIn("function closeStudioModal", studio.PAGE)

    def test_error_dialog_has_copy_action_and_copied_feedback(self):
        self.assertIn('id="error-copy"', studio.PAGE)
        self.assertIn('aria-label="Copy error details"', studio.PAGE)
        self.assertIn("navigator.clipboard.writeText(text)", studio.PAGE)
        self.assertIn("button.classList.add('is-copied')", studio.PAGE)
        self.assertIn("button.innerHTML=iconMarkup('check')", studio.PAGE)
        self.assertIn("#error-copy.is-copied", studio.PAGE)

    def test_offload_preference_is_scoped_to_model_and_moss_opens_advanced_settings(self):
        self.assertIn("const OFFLOAD_STATE_KEY='local-image-studio-offload-by-model-v1';", studio.PAGE)
        self.assertIn("let activeOffloadModelId=null;", studio.PAGE)
        self.assertIn("saveOffloadPreference(activeOffloadModelId,$('offload').checked);", studio.PAGE)
        self.assertIn("if(m.id==='moss-image-nsfw'||m.id==='moss-image-nsfw-edit')setAdvancedOpen(true);", studio.PAGE)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.outputs = root / "outputs"
        self.outputs.mkdir()
        self.vault = root / "prompt-vault.json"
        self.store = StudioStore(root / "data/studio.sqlite3", self.outputs, self.vault)
        self.store.initialize()
        self.old_store, self.old_out = studio.STORE, studio.OUT_DIR
        studio.STORE, studio.OUT_DIR = self.store, self.outputs
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), studio.Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)
        studio.STORE, studio.OUT_DIR = self.old_store, self.old_out
        self.temp.cleanup()

    def request(self, method, path, payload=None):
        code, content_type, data, _headers = self.request_full(method, path, payload)
        return code, content_type, data

    def request_full(self, method, path, payload=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        body = json.dumps(payload).encode() if payload is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        data = response.read()
        result = (
            response.status,
            response.getheader("Content-Type"),
            data,
            {key.lower(): value for key, value in response.getheaders()},
        )
        connection.close()
        return result

    @staticmethod
    def fake_png2webp_module():
        module = types.ModuleType("png2webp")

        class FakeConversionError(ValueError):
            pass

        def convert_bytes(source, *, quality, mode, force, max_pixels):
            if source == b"bad image":
                raise FakeConversionError("Could not decode image")
            output = b"RIFF-test-WEBP"
            return types.SimpleNamespace(
                width=2,
                height=2,
                source_size=len(source),
                output_size=len(output),
                mode="lossless" if mode == "auto" else mode,
                data=output,
                converted=True,
                reason=None,
                savings_bytes=len(source) - len(output),
                savings_percent=(1 - len(output) / len(source)) * 100,
            )

        module.ConversionError = FakeConversionError
        module.convert_bytes = convert_bytes
        return module

    def test_webp_status_explains_core_setup(self):
        code, _content_type, body = self.request("GET", "/api/tools/webp/status")
        self.assertEqual(code, 200)
        result = json.loads(body)
        self.assertIn("available", result)
        if not result["available"]:
            self.assertIn("requirements.txt", result["install_command"])
            convert_code, _convert_type, convert_body = self.request(
                "POST", "/api/tools/webp/convert", {"files": []}
            )
            self.assertEqual(convert_code, 503)
            self.assertIn("requirements.txt", json.loads(convert_body)["install_command"])

    def test_webp_real_library_conversion_when_core_dependency_is_installed(self):
        if not studio.webp_converter_status()["available"]:
            self.skipTest("Studio WebP dependencies are not installed in this Python environment")
        from io import BytesIO
        from PIL import Image

        source_image = Image.new("RGBA", (8, 8), (30, 90, 150, 160))
        source_buffer = BytesIO()
        source_image.save(source_buffer, format="PNG")
        payload = {
            "files": [{
                "name": "real.png",
                "data": "data:image/png;base64," + base64.b64encode(source_buffer.getvalue()).decode(),
            }],
            "mode": "lossless",
            "force": True,
        }
        code, content_type, body = self.request(
            "POST", "/api/tools/webp/convert", payload
        )
        self.assertEqual(code, 200)
        self.assertEqual(content_type, "image/webp")
        with Image.open(BytesIO(body)) as converted:
            self.assertEqual(converted.getpixel((0, 0)), (30, 90, 150, 160))
        self.assertEqual(list(self.outputs.glob("*.webp")), [])

    def test_webp_single_conversion_returns_webp_and_does_not_save_to_outputs(self):
        source = b"an image payload larger than the fake WebP"
        payload = {
            "files": [{
                "name": "upload.png",
                "data": "data:image/png;base64," + base64.b64encode(source).decode(),
            }],
            "quality": 85,
            "mode": "auto",
        }
        fake_module = self.fake_png2webp_module()
        with patch.object(studio, "webp_converter_status", return_value={"available": True}), \
                patch.dict(sys.modules, {"png2webp": fake_module}):
            code, content_type, body, headers = self.request_full(
                "POST", "/api/tools/webp/convert", payload
            )
        self.assertEqual(code, 200)
        self.assertEqual(content_type, "image/webp")
        self.assertEqual(body, b"RIFF-test-WEBP")
        self.assertEqual(headers["cache-control"], "private, no-store")
        report = json.loads(base64.b64decode(headers["x-studio-webp-report"]))
        self.assertEqual(report["converted_count"], 1)
        self.assertEqual(report["results"][0]["output_name"], "upload.webp")
        self.assertEqual(list(self.outputs.glob("*.webp")), [])

    def test_webp_batch_returns_zip_with_report_and_unique_names(self):
        payload = {
            "files": [
                {"name": "same.png", "data": "data:image/png;base64," + base64.b64encode(b"first image payload").decode()},
                {"name": "same.jpg", "data": "data:image/jpeg;base64," + base64.b64encode(b"second image payload").decode()},
            ],
            "mode": "lossless",
        }
        fake_module = self.fake_png2webp_module()
        with patch.object(studio, "webp_converter_status", return_value={"available": True}), \
                patch.dict(sys.modules, {"png2webp": fake_module}):
            code, content_type, body, _headers = self.request_full(
                "POST", "/api/tools/webp/convert", payload
            )
        self.assertEqual(code, 200)
        self.assertEqual(content_type, "application/zip")
        import io
        import zipfile
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            self.assertEqual(set(archive.namelist()), {
                "same.webp", "same-2.webp", "conversion-report.json",
            })
            report = json.loads(archive.read("conversion-report.json"))
        self.assertEqual(report["converted_count"], 2)

    def test_webp_rejects_locked_gallery_images_and_path_traversal(self):
        image = self.outputs / "private.png"
        image.write_bytes(b"private image bytes")
        self.store.reconcile_files()
        code, _body = studio.update_gallery_metadata({"name": image.name, "nsfw": True})
        self.assertEqual(code, 200)
        fake_module = self.fake_png2webp_module()
        with patch.object(studio, "webp_converter_status", return_value={"available": True}), \
                patch.dict(sys.modules, {"png2webp": fake_module}):
            locked_code, _ctype, locked_body = self.request(
                "POST", "/api/tools/webp/convert", {"gallery_names": [image.name]}
            )
            path_code, _ctype, path_body = self.request(
                "POST", "/api/tools/webp/convert", {"gallery_names": ["../private.png"]}
            )
        self.assertEqual(locked_code, 403)
        self.assertIn("Unlock NSFW", json.loads(locked_body)["error"])
        self.assertEqual(path_code, 400)
        self.assertIn("plain filenames", json.loads(path_body)["error"])

    def test_webp_converts_saved_asset_without_persisting_output(self):
        source = b"\x89PNG\r\n\x1a\nasset image payload"
        asset = self.store.create_source_asset("saved-reference.png", "image/png", source)
        fake_module = self.fake_png2webp_module()
        with patch.object(studio, "webp_converter_status", return_value={"available": True}), \
                patch.dict(sys.modules, {"png2webp": fake_module}):
            code, content_type, body, headers = self.request_full(
                "POST", "/api/tools/webp/convert", {"asset_ids": [asset["id"]]}
            )
            missing_code, _missing_type, missing_body = self.request(
                "POST", "/api/tools/webp/convert", {"asset_ids": ["a" * 32]}
            )
            invalid_code, _invalid_type, invalid_body = self.request(
                "POST", "/api/tools/webp/convert", {"asset_ids": ["../asset.png"]}
            )
        self.assertEqual(code, 200)
        self.assertEqual(content_type, "image/webp")
        self.assertEqual(body, b"RIFF-test-WEBP")
        report = json.loads(base64.b64decode(headers["x-studio-webp-report"]))
        self.assertEqual(report["results"][0]["source_name"], "saved-reference.png")
        self.assertEqual(missing_code, 404)
        self.assertIn("Asset not found", json.loads(missing_body)["error"])
        self.assertEqual(invalid_code, 400)
        self.assertIn("Asset identifiers", json.loads(invalid_body)["error"])
        self.assertEqual(list(self.outputs.glob("*.webp")), [])

    def test_webp_openapi_documents_optional_converter(self):
        code, _content_type, body = self.request("GET", "/api/openapi.json")
        self.assertEqual(code, 200)
        spec = json.loads(body)
        self.assertIn("/api/tools/webp/status", spec["paths"])
        convert = spec["paths"]["/api/tools/webp/convert"]["post"]
        self.assertEqual(
            convert["requestBody"]["content"]["application/json"]["schema"]["$ref"],
            "#/components/schemas/WebpConvertRequest",
        )
        schema = spec["components"]["schemas"]["WebpConvertRequest"]
        self.assertIn("asset_ids", schema["properties"])
        self.assertIn("Asset id", schema["description"])

    def test_notification_settings_never_return_credentials_and_validate_enabled_channels(self):
        code, _content_type, body = self.request(
            "POST", "/api/settings/notifications",
            {"telegram_enabled": True, "telegram_bot_token": "secret", "telegram_chat_id": "42"},
        )
        self.assertEqual(code, 200)
        saved = json.loads(body)["settings"]
        self.assertTrue(saved["telegram_token_set"])
        self.assertNotIn("secret", body.decode())
        code, _content_type, body = self.request("GET", "/api/settings/notifications")
        self.assertEqual(code, 200)
        self.assertNotIn("telegram_bot_token", json.loads(body))
        code, _content_type, body = self.request(
            "POST", "/api/settings/notifications",
            {"email_enabled": True, "smtp_host": "smtp.example.com"},
        )
        self.assertEqual(code, 400)
        self.assertIn("sender", json.loads(body)["error"])
        code, _content_type, body = self.request(
            "POST", "/api/settings/notifications",
            {"telegram_enabled": True, "telegram_bot_token": "123456:ABCDEF",
             "telegram_chat_id": "123456"},
        )
        self.assertEqual(code, 400)
        self.assertIn("bot's own ID", json.loads(body)["error"])

    def test_telegram_http_error_includes_telegram_description(self):
        from io import BytesIO
        from unittest.mock import patch
        from urllib.error import HTTPError
        body = json.dumps({
            "ok": False, "error_code": 403,
            "description": "Forbidden: the bot can't send messages to the bot",
        }).encode()
        error = HTTPError(
            "https://api.telegram.org/bot123456:ABCDEF/sendMessage", 403,
            "Forbidden", {}, BytesIO(body),
        )
        with patch.object(studio, "urlopen", side_effect=error):
            ok, message = studio.send_telegram_notification(
                {"telegram_bot_token": "123456:ABCDEF", "telegram_chat_id": "123456"},
                "hello",
            )
        self.assertFalse(ok)
        self.assertIn("403", message)
        self.assertIn("can't send messages to the bot", message)

    def test_telegram_photo_uploads_multipart_with_caption(self):
        from unittest.mock import patch
        image = Path(self.temp.name) / "result.png"
        image.write_bytes(b"\x89PNG\r\n fake photo bytes")
        captured = {}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, _size=-1):
                return b'{"ok":true,"result":{}}'

        def fake_urlopen(request, timeout=None):
            captured["request"] = request
            captured["timeout"] = timeout
            return FakeResponse()

        with patch.object(studio, "urlopen", side_effect=fake_urlopen):
            ok, error = studio.send_telegram_photo(
                {"telegram_bot_token": "123456:ABCDEF", "telegram_chat_id": "424242"},
                "Generation completed\nModel: flux3", image,
            )
        self.assertEqual((ok, error), (True, ""))
        request = captured["request"]
        self.assertTrue(request.full_url.endswith("/sendPhoto"))
        self.assertTrue(request.headers["Content-type"].startswith("multipart/form-data"))
        body = request.data
        self.assertIn(b'name="chat_id"', body)
        self.assertIn(b"\r\n\r\n424242\r\n", body)
        self.assertIn(b'name="caption"', body)
        self.assertIn(b"Generation completed", body)
        self.assertIn(b'filename="result.png"', body)
        self.assertIn(b"fake photo bytes", body)

    def test_generation_notification_sends_photo_only_when_done(self):
        from unittest.mock import patch
        self.store.save_notification_settings("local", {
            "telegram_enabled": True, "telegram_bot_token": "123456:ABCDEF",
            "telegram_chat_id": "424242", "email_enabled": False,
        })
        image = Path(self.temp.name) / "result.png"
        image.write_bytes(b"\x89PNG\r\n fake photo bytes")
        metadata = {
            "model": "flux3", "w": 768, "h": 768,
            "prompt": "A lighthouse (test) at dawn! 100% calm.",
        }
        with patch.object(studio, "send_telegram_photo", return_value=(True, "")) as photo, \
                patch.object(studio, "send_telegram_notification", return_value=(True, "")) as text:
            studio.send_generation_notification("local", "done", metadata, 12, str(image))
            photo.assert_called_once()
            self.assertEqual(photo.call_args[0][2], str(image))
            self.assertIn("Generation completed", photo.call_args[0][1])
            self.assertIn(">", photo.call_args[0][1])
            self.assertIn(r"A lighthouse \(test\) at dawn\! 100% calm\.", photo.call_args[0][1])
            text.assert_not_called()
            photo.reset_mock()
            studio.send_generation_notification("local", "error", metadata, 12, str(image))
            photo.assert_not_called()
            text.assert_called_once()
            self.assertIn("Generation failed", text.call_args[0][1])
            self.assertIn(">", text.call_args[0][1])
            text.reset_mock()
            photo.side_effect = [(False, "boom")]
            studio.send_generation_notification("local", "done", metadata, 12, str(image))
            photo.assert_called_once()
            text.assert_called_once()

    def test_model_visibility_endpoint_hides_and_restores_models(self):
        def visible_by_id():
            code, _content_type, body = self.request("GET", "/api/models")
            self.assertEqual(code, 200)
            return {model["id"]: model["visible"] for model in json.loads(body)}

        self.assertTrue(all(visible_by_id().values()))
        code, _content_type, body = self.request(
            "POST", "/api/settings/models/visibility",
            {"model_id": "qwen", "visible": False},
        )
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["hidden_model_ids"], ["qwen"])
        self.assertFalse(visible_by_id()["qwen"])
        code, _content_type, _body = self.request(
            "POST", "/api/settings/models/visibility",
            {"model_id": "unknown-model", "visible": False},
        )
        self.assertEqual(code, 400)
        code, _content_type, _body = self.request(
            "POST", "/api/settings/models/visibility",
            {"model_id": "qwen", "visible": "yes"},
        )
        self.assertEqual(code, 400)
        code, _content_type, body = self.request(
            "POST", "/api/settings/models/visibility",
            {"model_id": "qwen", "visible": True},
        )
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["hidden_model_ids"], [])
        self.assertTrue(visible_by_id()["qwen"])
        page = studio.PAGE
        self.assertIn('id="model-visibility-list"', page)
        self.assertIn("model-option-hide", page)
        self.assertIn("function renderModelVisibilitySettings()", page)

    def test_existing_gallery_contract_and_uploaded_source_route(self):
        (self.outputs / "edited.png").write_bytes(b"generated bytes")
        upload = self.outputs / "upload.jpg"
        upload.write_bytes(b"original uploaded bytes")
        self.store.register_generated_image(
            "edited.png", {"model": "qwen", "prompt": "An edit"},
            [str(upload)], [None], ["camera.jpg"],
        )

        code, _content_type, body = self.request("GET", "/api/gallery")
        self.assertEqual(code, 200)
        item = json.loads(body)[0]
        self.assertEqual(item["name"], "edited.png")
        self.assertEqual(item["meta"]["prompt"], "An edit")
        source = item["meta"]["source_assets"][0]
        self.assertEqual(source["name"], "camera.jpg")
        self.assertEqual(item["meta"]["source_references"][0]["type"], "uploaded")

        code, content_type, body = self.request(
            "GET", "/source-assets/" + source["id"]
        )
        self.assertEqual(code, 200)
        self.assertEqual(content_type, "image/jpeg")
        self.assertEqual(body, b"original uploaded bytes")

    def test_metadata_and_prompt_endpoints_use_sqlite(self):
        (self.outputs / "image.png").write_bytes(b"generated bytes")
        self.store.register_generated_image(
            "image.png", {"model": "qwen", "prompt": "A test"}
        )
        code, _content_type, body = self.request(
            "POST", "/api/gallery/update",
            {"name": "image.png", "favorite": True, "tags": ["one", "one"],
             "collection": "Set"},
        )
        self.assertEqual(code, 200)
        self.assertTrue(json.loads(body)["item"]["meta"]["favorite"])
        code, _content_type, body = self.request(
            "POST", "/api/prompt-vault/save", {"title": "Idea", "prompt": "A scene"}
        )
        self.assertEqual(code, 200)
        idea_id = json.loads(body)["item"]["id"]
        code, _content_type, body = self.request("GET", "/api/prompt-vault")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["items"][0]["prompt"], "A scene")
        code, _content_type, _body = self.request(
            "POST", "/api/prompt-vault/delete", {"id": idea_id}
        )
        self.assertEqual(code, 200)

    def test_favorite_count_and_featured_filter_metadata(self):
        (self.outputs / "curated.png").write_bytes(b"generated bytes")
        self.store.register_generated_image(
            "curated.png", {"model": "qwen", "prompt": "A test"}
        )
        code, _content_type, body = self.request(
            "POST", "/api/media/favorite",
            {"type": "gallery", "id": "curated.png", "favorite": True},
        )
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["favorite_count"], 1)
        code, _content_type, body = self.request(
            "POST", "/api/gallery/featured",
            {"name": "curated.png", "featured": True},
        )
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["like_count"], 1)
        item = self.store.gallery()[0]["meta"]
        self.assertTrue(item["favorite"])
        self.assertEqual(item["favorite_count"], 1)
        self.assertTrue(item["featured"])
        self.assertEqual(item["like_count"], 1)
        code, _content_type, body = self.request(
            "POST", "/api/gallery/featured",
            {"name": "curated.png", "featured": False},
        )
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["like_count"], 0)
        code, _content_type, body = self.request(
            "POST", "/api/media/favorite",
            {"type": "gallery", "id": "curated.png", "favorite": True},
        )
        self.assertEqual(json.loads(body)["favorite_count"], 1)
        page = studio.PAGE
        self.assertIn("gallery-featured-only", page)
        self.assertIn("lb-info-open", page)
        self.assertIn("lb-info-back", page)
    def test_estimate_endpoint_returns_matching_history_and_no_history_state(self):
        request = {
            "model": "qwen", "w": 768, "h": 768, "steps": 20,
            "cfg": 4, "extra": "", "reference_count": 0, "reference_bytes": 0,
        }
        config = studio.generation_estimate_config(
            studio.get_model("qwen"), request, 0, 0
        )
        for seconds in (100, 120, 140):
            run_id = self.store.start_generation_run(config)
            self.store.finish_generation_run(run_id, "succeeded", seconds)

        code, _content_type, body = self.request("POST", "/api/estimate", request)
        self.assertEqual(code, 200)
        estimate = json.loads(body)
        self.assertTrue(estimate["available"])
        self.assertEqual(estimate["scope"], "configuration")
        self.assertEqual(estimate["sample_count"], 3)
        self.assertEqual(estimate["seconds"], 120)

        code, _content_type, body = self.request(
            "POST", "/api/estimate", {"model": "unknown"}
        )
        self.assertEqual(code, 400)
        self.assertEqual(json.loads(body)["error"], "Unknown model")

    def test_model_catalog_exposes_all_user_usage_and_model_metadata(self):
        config = {
            "model": "qwen", "backend": "local", "width": 768, "height": 768,
            "steps": 20, "cfg": 4.0, "extra": "", "edit_mode": False,
            "reference_count": 0, "reference_bytes": 0,
        }
        first = self.store.start_generation_run(config)
        self.store.finish_generation_run(first, "succeeded", 30)
        with self.store.connection() as conn:
            conn.execute(
                "INSERT INTO users(id,username,is_local,created_at) VALUES(?,?,?,?)",
                ("catalog-user", "Catalog user", 0, 1),
            )
        second = self.store.start_generation_run(config, "catalog-user")
        self.store.finish_generation_run(second, "succeeded", 50)

        code, _content_type, body = self.request("GET", "/api/models")
        self.assertEqual(code, 200)
        models = {model["id"]: model for model in json.loads(body)}
        qwen = models["qwen"]
        self.assertEqual(qwen["display_name"], "Qwen-Image 2.1 Uncensored")
        self.assertEqual(qwen["model_censorship"], "uncensored")
        self.assertEqual(qwen["text_encoder_censorship"], "uncensored")
        self.assertEqual(qwen["workflow"], "generation")
        self.assertEqual(qwen["total_uses"], 2)
        self.assertEqual(qwen["successful_uses"], 2)
        self.assertEqual(qwen["average_seconds"], 40)
        self.assertEqual(models["flux3-edit"]["workflow"], "edit-focused")
        self.assertEqual(qwen["family"], "Qwen")
        self.assertEqual(models["flux3"]["family"], "FLUX")
        self.assertEqual(models["moss-image-nsfw"]["family"], "MOSS")
        for model_id in ("flux3", "flux3-edit"):
            model = models[model_id]
            self.assertEqual(model["model_censorship"], "unknown")
            self.assertEqual(model["text_encoder_censorship"], "uncensored")
            self.assertNotIn("uncensored", model["display_name"].lower())
            self.assertIn("censorship status is unverified", model["description"].lower())
            self.assertIn("text encoder is uncensored", model["description"].lower())
        flux2 = models["mflux-flux2"]
        self.assertEqual(flux2["image_mode"], "init")
        self.assertTrue(flux2["image_strength"])
        self.assertEqual(flux2["max_images"], 1)
        self.assertEqual(models["flux3"]["runner"], "scripts/sd.sh")
        self.assertEqual(flux2["runner"], "mflux-generate-flux2")

    def test_moss_reference_edit_model_registration_and_family_filter(self):
        code, _content_type, body = self.request("GET", "/api/models")
        self.assertEqual(code, 200)
        models = {item["id"]: item for item in json.loads(body)}
        edit = models["moss-image-nsfw-edit"]
        self.assertEqual(edit["family"], "MOSS")
        self.assertTrue(edit["offload"])
        self.assertTrue(edit["image"])
        self.assertTrue(edit["requires_images"])
        self.assertEqual(edit["max_images"], 1)
        self.assertTrue(edit["offload_default"])
        self.assertEqual(edit["defaults"], {"w": 512, "h": 512, "steps": 20, "cfg": 3.0})
        self.assertIn("Qwen3.5-9B mmproj-BF16", edit["vision_encoder"])
        self.assertIn("model-family-filters", studio.PAGE)
        self.assertIn("selectedModelFamily='all'", studio.PAGE)
        code, _content_type, body = self.request(
            "POST", "/api/generate",
            {"model": "moss-image-nsfw-edit", "prompt": "Describe an edit"},
        )
        self.assertEqual(code, 400)
        self.assertIn("Choose one or more", json.loads(body)["error"])

        script = (Path(studio.__file__).parent / "scripts" / "sd.sh").read_text()
        self.assertIn("moss|moss-edit) MODEL_DIR=\"moss-nsfw\" ;;", script)
        self.assertIn('MODEL_ARGS=(--tokenizer "$MODELS/$TOKENIZER_FILE"', script)
        self.assertIn('ENCODER_ARGS+=(--llm_vision "$MODELS/$VISION_FILE")', script)
        self.assertIn('dl "$VISION_REPO" "$VISION_FILE" "Qwen3.5 vision projector"', script)
        self.assertIn(
            '"$VENV/bin/hf" download "$EDIT_LORA_REPO" "$EDIT_LORA_FILE" --local-dir "$MODELS/lora"',
            script,
        )
        self.assertIn('EXTRA+=(-r "$image")', script)

    def test_flux1_abliterated_catalog_and_offload_options(self):
        code, _content_type, body = self.request("GET", "/api/models")
        self.assertEqual(code, 200)
        models = {item["id"]: item for item in json.loads(body)}
        flux1 = models["flux1-abliterated"]
        self.assertEqual(flux1["defaults"], {"w": 768, "h": 768, "steps": 20})
        self.assertEqual(flux1["model_censorship"], "uncensored")
        self.assertEqual(flux1["text_encoder_censorship"], "unknown")
        self.assertIn("T5-XXL", flux1["text_encoder"])
        self.assertTrue(flux1["image"])
        self.assertEqual(flux1["image_mode"], "init")
        self.assertTrue(flux1["image_strength"])
        self.assertEqual(flux1["image_strength_default"], 0.8)
        self.assertEqual(flux1["max_images"], 1)
        self.assertTrue(flux1["offload"])
        self.assertFalse(flux1["offload_default"])
        self.assertNotIn("mflux-flux1-schnell", models)
        self.assertNotIn("mflux-flux1-schnell", studio.PAGE)

        flux1_entry = next(item for item in studio.MODELS if item["id"] == "flux1-abliterated")
        self.assertEqual(flux1_entry["env"], {"MODEL": "flux1"})
        self.assertEqual(flux1_entry["kind"], "script")
        self.assertIn("m.image_strength_default??''", studio.PAGE)
        advanced_settings = studio.PAGE.split('<div id="advanced-options" hidden>', 1)[1].split(
            '\n   </div>', 1
        )[0]
        self.assertIn('id="image-strength-wrap"', advanced_settings)
        sd_script = (Path(studio.__file__).parent / "scripts" / "sd.sh").read_text()
        self.assertIn('EXTRA+=(--init-img "$image" --strength "${IMAGE_STRENGTH:-0.8}")', sd_script)

        group = next(item for item in studio.storage_groups() if item["id"] == "flux1")
        self.assertEqual(group["models"], ["flux1-abliterated"])
        expected_files = {
            "T8-flux.1-dev-abliterated-V2-GGUF-Q4_K_M.gguf",
            "t5-v1_1-xxl-encoder-Q5_K_M.gguf",
            "clip_l.safetensors",
            "ae.safetensors",
        }
        present = {item["name"] for item in group["files"]}
        self.assertEqual(set(group["missing_files"]), expected_files - present)
        self.assertIn('id="offload-wrap"', studio.PAGE)
        self.assertIn("offload:$('offload').checked", studio.PAGE)
        self.assertIn('env["OFFLOAD"] = "1" if offload else "0"', Path(studio.__file__).read_text())

    def test_moss_nsfw_lora_model_catalog_and_storage(self):
        code, _content_type, body = self.request("GET", "/api/models")
        self.assertEqual(code, 200)
        models = {item["id"]: item for item in json.loads(body)}
        moss = models["moss-image-nsfw"]
        self.assertEqual(moss["defaults"], {"w": 1024, "h": 1024, "steps": 30, "cfg": 3.0})
        self.assertTrue(moss["cfg"])
        self.assertTrue(moss["offload_default"])
        self.assertIn("moss_xvstyle", moss["description"])
        self.assertTrue(any("NSFW LoRA" in link[0] for link in moss["links"]))

        group = next(item for item in studio.storage_groups() if item["id"] == "moss-nsfw")
        self.assertEqual(
            set(group["models"]),
            {"moss-image-nsfw", "moss-image-nsfw-edit"},
        )
        expected_files = {
            "MOSS-Image-SFT-Q4_K_S.gguf",
            "Qwen3.5-9B-Q4_K_M.gguf",
            "tokenizer/tokenizer.json",
            "vae/diffusion_pytorch_model.safetensors",
            "lora/MOSS-Image-NSFW-Uncensored-LoRA-Alternative-1750-F16.gguf",
        }
        present = {item["name"] for item in group["files"]}
        self.assertEqual(set(group["missing_files"]), expected_files - present)
        self.assertEqual(
            set(group["optional_files"]),
            {"mmproj-BF16.gguf", "lora/armV5-moss-edit-lora.safetensors"},
        )
        script = (Path(studio.__file__).parent / "scripts" / "sd.sh").read_text()
        self.assertIn('MODEL_ARGS=(--tokenizer "$MODELS/$TOKENIZER_FILE"', script)
        self.assertIn('PROMPT="moss_xvstyle, $PROMPT <lora:', script)

    def test_moss_lora_download_uses_hugging_face_root_and_local_lora_directory(self):
        script = (Path(studio.__file__).parent / "scripts" / "sd.sh").read_text()
        self.assertIn(
            '"$VENV/bin/hf" download "$LORA_REPO" "$LORA_FILE" --local-dir "$MODELS/lora"',
            script,
        )
        self.assertNotIn('dl "$LORA_REPO" "lora/$LORA_FILE"', script)

    def test_offload_is_part_of_estimate_configuration_only_for_supported_models(self):
        flux1 = studio.get_model("flux1-abliterated")
        default_config = studio.generation_estimate_config(flux1, {"model": flux1["id"]})
        self.assertFalse(default_config["offload"])
        changed_config = studio.generation_estimate_config(
            flux1, {"model": flux1["id"], "offload": True}
        )
        self.assertTrue(changed_config["offload"])
        qwen_config = studio.generation_estimate_config(
            studio.get_model("qwen"), {"model": "qwen"}
        )
        self.assertTrue(qwen_config["offload"])
        mflux_config = studio.generation_estimate_config(
            studio.get_model("mflux-flux2"), {"model": "mflux-flux2"}
        )
        self.assertNotIn("offload", mflux_config)

    def test_upload_asset_endpoint_lists_independent_library_item(self):
        image = b"\xff\xd8\xffuploaded bytes"
        payload = {
            "name": "portrait.jpg",
            "data": "data:image/jpeg;base64," + base64.b64encode(image).decode(),
        }
        code, _content_type, body = self.request("POST", "/api/assets", payload)
        self.assertEqual(code, 201)
        item = json.loads(body)["item"]
        self.assertEqual(item["name"], "portrait.jpg")
        self.assertEqual(item["mime_type"], "image/jpeg")
        self.assertEqual(self.store.source_asset(item["id"])[0].read_bytes(), image)

        code, _content_type, body = self.request("GET", "/api/assets")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["items"][0]["id"], item["id"])

        code, _content_type, body = self.request(
            "POST", "/api/assets/delete", {"id": item["id"]}
        )
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["item"]["use_count"], 0)
        code, _content_type, body = self.request("GET", "/api/assets")
        self.assertEqual(json.loads(body)["items"], [])

    def test_asset_preview_is_not_gated_by_nsfw_status_of_generated_result(self):
        asset_bytes = b"\xff\xd8\xffasset bytes"
        asset = self.store.create_source_asset("reference.jpg", "image/jpeg", asset_bytes)
        (self.outputs / "nsfw-result.png").write_bytes(b"generated image")
        self.store.register_generated_image(
            "nsfw-result.png", {"prompt": "Private result"},
            source_asset_ids=[asset["id"]], source_names=["reference.jpg"],
        )
        code, _content_type, _body = self.request(
            "POST", "/api/gallery/update", {"name": "nsfw-result.png", "nsfw": True}
        )
        self.assertEqual(code, 200)

        for path in (asset["url"], asset["thumbnail_url"]):
            code, content_type, body = self.request("GET", path)
            self.assertEqual(code, 200, path)
            self.assertEqual(content_type, "image/jpeg")
            self.assertEqual(body, asset_bytes)

        previous_password = studio.os.environ.pop("NSFW_PASSWORD", None)
        try:
            code, _content_type, _body = self.request("GET", "/outputs/nsfw-result.png")
            self.assertEqual(code, 403)
        finally:
            if previous_password is not None:
                studio.os.environ["NSFW_PASSWORD"] = previous_password

    def test_temporary_nsfw_reveal_requires_password_and_returns_only_marked_image(self):
        (self.outputs / "private.png").write_bytes(b"private image bytes")
        self.store.register_generated_image("private.png", {"prompt": "Private"})
        code, _content_type, body = self.request(
            "POST", "/api/gallery/update", {"name": "private.png", "nsfw": True}
        )
        self.assertEqual(code, 200)
        previous = studio.os.environ.get("NSFW_PASSWORD")
        studio.os.environ["NSFW_PASSWORD"] = "correct horse"
        try:
            code, _content_type, body = self.request(
                "POST", "/api/nsfw/reveal", {"name": "private.png", "password": "wrong"}
            )
            self.assertEqual(code, 403)
            self.assertEqual(json.loads(body)["error"], "Incorrect password")

            code, content_type, body = self.request(
                "POST", "/api/nsfw/reveal",
                {"name": "private.png", "password": "correct horse"},
            )
            self.assertEqual(code, 200)
            self.assertEqual(content_type, "image/png")
            self.assertEqual(body, b"private image bytes")

            code, _content_type, body = self.request(
                "POST", "/api/nsfw/reveal",
                {"name": "not-private.png", "password": "correct horse"},
            )
            self.assertEqual(code, 404)
        finally:
            if previous is None:
                studio.os.environ.pop("NSFW_PASSWORD", None)
            else:
                studio.os.environ["NSFW_PASSWORD"] = previous

    def test_page_uses_local_lucide_sprite_for_mini_apps_and_asset_actions(self):
        code, content_type, body = self.request("GET", "/")
        self.assertEqual(code, 200)
        self.assertIn("text/html", content_type)
        page = body.decode()
        for icon in (
            "image-plus", "folder-open", "sparkles", "lock-keyhole", "trash", "eye", "x",
            "circle-help", "settings", "keyboard", "plus", "download", "maximize",
            "minimize", "chevron-left", "chevron-right", "chevron-down", "star",
            "layout-grid", "images", "check", "pencil",
        ):
            self.assertIn('id="lucide-' + icon + '"', page)
        self.assertIn('id="lucide-settings" viewBox="0 0 24 24"><path d="M9.671 4.136', page)
        self.assertIn('<circle cx="12" cy="12" r="3"/></symbol>', page)
        self.assertIn("className='media-preview'", page)
        self.assertIn("className='media-delete delete-overlay'", page)
        self.assertIn('id="generation-running-track"', page)
        self.assertIn('class="launch-progress-ring"', page)
        self.assertIn("stroke:color-mix(in srgb,var(--text) 72%,transparent);stroke-width:3.5", page)
        self.assertIn(".launch-progress-ring .ring-value{stroke:#ffad49}", page)
        self.assertIn("stroke-dasharray:201.06", page)
        self.assertIn("inset:-3px;width:calc(100% + 6px)", page)
        self.assertIn("compact.classList.toggle('is-generating',!!running)", page)
        self.assertIn(".modal-close-icon .ui-icon", page)
        self.assertIn("input,textarea,select{font-size:16px!important}", page)
        self.assertIn(".mini-app-progress-fill{display:block;height:100%;width:0", page)
        self.assertIn("generation-modal.keyboard-open", page)
        self.assertNotIn("$('assets-search').focus()", page)
        self.assertIn('id="config-button" class="header-icon-button"', page)
        self.assertIn('id="shortcuts-button" class="header-icon-button"', page)
        self.assertIn('id="stats-button" class="header-icon-button" type="button" aria-label="Statistics" title="Statistics"', page)
        self.assertIn('href="#lucide-chart-column-increasing"', page)
        self.assertNotIn('id="stats-button" type="button">Stats', page)
        self.assertIn('id="model-picker-trigger" type="button" aria-haspopup="listbox"', page)
        self.assertIn('id="model-search" type="search"', page)
        self.assertIn('id="model-search-toggle" type="button" aria-expanded="false"', page)
        self.assertIn('id="model-options" role="listbox"', page)
        self.assertIn('id="model-details-panel" hidden aria-labelledby="model-details-title"', page)
        self.assertIn('id="model-info-modal" aria-labelledby="model-info-title"', page)
        self.assertIn('id="model-info-links"', page)
        self.assertIn("modelLink.addEventListener('click',()=>openModelDetails(model))", page)
        self.assertIn("const links=$('model-info-links');links.replaceChildren();", page)
        self.assertIn('id="model-details-back" class="model-details-back"', page)
        self.assertIn(".model-choice-name{overflow:visible", page)
        self.assertIn("#model-options[hidden],#model-search[hidden]{display:none!important}", page)
        self.assertIn("#model-picker-popup h3#model-details-title", page)
        self.assertIn("max-height:min(44vh,420px)", page)
        self.assertIn("function modelPickerSorted()", page)
        self.assertIn("function modelCensorshipBadge(model)", page)
        self.assertIn("function openModelDetails(model)", page)
        self.assertIn("function closeModelDetails()", page)
        self.assertIn("function openModelPicker()", page)
        self.assertIn("if(isMobileViewport())", page)
        self.assertIn("$('model-picker-modal-content').appendChild(popup)", page)
        self.assertIn("$('model-picker-modal').addEventListener('close',restoreModelPicker)", page)
        self.assertIn('id="model-picker-modal" aria-labelledby="model-picker-title"', page)
        self.assertIn('id="model-picker-close" class="modal-close-icon"', page)
        self.assertIn("#generation-modal.is-generating.show-details{", page)
        self.assertIn("position:fixed;inset:0;margin:0;width:100vw;height:100vh;height:100dvh", page)
        self.assertIn("#generation-modal.is-generating:not(.show-details){", page)
        self.assertIn("inset:auto 0 0;top:auto;left:0;right:0", page)
        self.assertNotIn("$('model-search').focus();}", page)
        self.assertIn("event.stopPropagation();\n       $('model').value=model.id;", page)
        self.assertNotIn("$('model-details-modal').showModal()", page)
        self.assertIn("#generation-modal:not(.is-generating):not(.is-complete):not(.has-run-details) #generation-result{display:none}", page)
        self.assertIn("justify-content:space-between;gap:12px;width:100%", page)
        self.assertIn("if(latestJobStatus?.state==='running'&&!isMobileViewport()&&!modal.classList.contains('show-form'))", page)
        self.assertNotIn("useCount.toLocaleString()", page)
        self.assertIn("['Total uses (all users)'", page)
        self.assertIn("id=\"image-strength-wrap\" hidden", page)
        self.assertIn("image_strength:$('image-strength').value", page)
        advanced = page.split('<div id="advanced-options" hidden>', 1)[1].split('\n   </div>', 1)[0]
        self.assertNotIn('id="reset-form"', advanced)
        self.assertIn('<div class="generation-action-utilities">', page)
        self.assertIn('id="offload-wrap" class="offload-control" hidden', page)
        self.assertIn('type="checkbox" role="switch" aria-labelledby="offload-title" aria-describedby="offload-note"', page)
        self.assertIn(".offload-control{display:flex;align-items:center;justify-content:space-between", page)
        self.assertIn(".offload-switch input:checked+.offload-switch-track", page)
        self.assertIn("m.image_mode==='init'?'Starting image (img2img)'", page)
        self.assertIn("cmd += [\"--image\", input_paths[0]]", Path(studio.__file__).read_text())
        self.assertIn('id="mini-apps-close" class="modal-close-icon"', page)
        self.assertIn('id="mini-app-webp"', page)
        self.assertIn('id="webp-converter-modal"', page)
        self.assertIn("function openMediaLibrary(", page)
        self.assertIn("function mediaLibraryItems()", page)
        self.assertIn('data-media-filter="asset"', page)
        self.assertIn('data-media-filter="gallery"', page)
        self.assertIn("openMediaLibrary('webp')", page)
        self.assertNotIn('id="gallery-image-modal"', page)
        self.assertNotIn('id="webp-gallery-picker"', page)
        self.assertIn('id="lb-webp"', page)
        self.assertIn("selection:['gallery:'+item.name]", page)
        self.assertIn("asset_ids:assetIds,gallery_names:galleryNames", page)
        self.assertIn('id="webp-converter-footer"', page)
        self.assertIn('id="assets-modal-footer"', page)
        self.assertIn("$('assets-title').textContent=purpose==='webp'?'Select images to convert':'Media library'", page)
        self.assertIn("'Close image selection':'Close media library'", page)
        self.assertIn("'Choose supported PNG/JPEG images from Assets, generated images, or this device to convert to WebP.'", page)
        self.assertIn('id="assets-grid-scroll"', page)
        self.assertIn("#assets-modal{display:flex;flex-direction:column", page)
        self.assertIn("#assets-grid-scroll{flex:1;min-height:0;overflow:auto", page)
        self.assertIn("#assets-modal-footer{flex:none;", page)
        self.assertGreater(page.index('id="webp-download"'), page.index('id="webp-converter-footer"'))
        self.assertGreater(page.index('id="assets-add-selected"'), page.index('id="assets-modal-footer"'))
        self.assertIn('id="webp-progress" class="webp-progress" role="progressbar"', page)
        self.assertIn("#webp-converter-modal{display:flex;flex-direction:column", page)
        self.assertIn("#webp-converter-modal .webp-back{display:block;align-self:flex-start;width:max-content", page)
        self.assertIn("async function webpResponseBlob(response,requestId,sessionId)", page)
        self.assertIn("function invalidateWebpSession()", page)
        self.assertIn("removeAttribute('download')", page)
        self.assertIn("singleWebp&&(successful.length!==1||report.results?.length!==1)", page)
        self.assertIn("Generated image", page)
        self.assertIn("Originals are unchanged", page)
        self.assertIn('id="lb-copy-prompt"', page)
        self.assertIn('id="lb-copy-prompt" type="button" aria-live="polite"', page)
        self.assertIn("$('lb-copy-prompt').addEventListener('click',async()=>", page)
        self.assertIn("label.textContent='Copied'", page)
        self.assertIn("position:fixed;inset:0;margin:0;width:100vw;height:100vh;height:100dvh", page)
        self.assertIn("#config-modal *,#config-modal *::before,#config-modal *::after{box-sizing:border-box;min-width:0}", page)
        self.assertIn("#storage-content{width:100%;max-width:100%;overflow-x:auto", page)
        self.assertIn("grid-template-columns:repeat(3,minmax(0,1fr));align-items:stretch", page)
        self.assertIn('<span>Details</span>', page)
        self.assertIn('id="state" type="button"', page)
        self.assertIn("#generation-modal.is-generating.show-details #track,", page)
        self.assertIn("#generation-modal.is-complete #generation-success{display:flex}", page)
        for section in ("appearance", "history", "models", "token"):
            self.assertIn('id="config-tab-' + section + '"', page)
            self.assertIn('id="config-panel-' + section + '"', page)
        self.assertIn('role="tablist" aria-label="Configuration sections"', page)
        self.assertIn('id="copy-model-inventory"', page)
        self.assertIn("function modelInventoryMarkdown()", page)
        self.assertIn("'## Model details'", page)
        self.assertIn("function activateConfigTab(name,focus=false)", page)
        self.assertIn("history.pushState({assets:true},'','#assets')", page)
        self.assertIn("function syncAssetsRoute()", page)
        self.assertIn("$('assets-modal').addEventListener('close'", page)
        self.assertIn("image.dataset.fallbackTried!=='true'", page)
        self.assertIn("image.dataset.originalUrl='/source-assets/'+encodeURIComponent(reference.id)", page)
        self.assertIn("dialog:not(#generation-modal):not(#source-preview-modal) .modal-close-icon{position:absolute;top:12px;right:12px", page)
        self.assertIn(':root[data-keyboard-nav="true"] button:focus', page)
        self.assertIn("event.key==='Tab'", page)
        self.assertIn("delete document.documentElement.dataset.keyboardNav", page)
        self.assertIn("font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px", page)
        self.assertIn("#shortcuts-list dt{font-family:inherit;font-size:10px", page)
        self.assertIn("#shortcuts-list dd{margin:0;color:var(--muted);font:inherit}", page)
        self.assertIn('id="nsfw-reveal-modal"', page)
        self.assertIn("function bindNsfwRevealGesture(image,name,clickOwner=null)", page)
        self.assertIn("image.setPointerCapture(event.pointerId)", page)
        self.assertIn("function resetTemporaryNsfwReveal()", page)
        self.assertIn('id="cfg-range" type="range" min="0" max="10" step="0.5"', page)
        self.assertIn('id="cfg" type="number" step="0.5" min="0" max="30"', page)
        self.assertIn("function syncCfgControls(source)", page)
        self.assertIn("Lower CFG gives the model more freedom", page)
        self.assertIn("'Replace reference image'", page)
        self.assertIn("'Add selected as references ('+selected+')'", page)
        self.assertIn("const saveOnlyToLibrary=$('assets-modal').open", page)
        self.assertIn("if(saveOnlyToLibrary){", page)
        self.assertIn("saved to your library.", page)
        self.assertIn("method:'POST',cache:'no-store'", page)
        self.assertIn('id="nsfw-reveal-error"', page)
        for close_id in (
            "info-close", "stats-close", "config-close", "prompt-vault-close",
            "mini-apps-close", "webp-converter-close", "compare-close", "assets-close", "source-preview-close",
            "shortcuts-close",
        ):
            self.assertIn('id="' + close_id + '" class="modal-close-icon"', page)
        for close_label in (
            "Close error message", "Close model selection",
            "Close image source options", "Close NSFW unlock",
        ):
            self.assertIn('aria-label="' + close_label + '"', page)

    def test_generation_collection_picker_is_inline(self):
        page = studio.PAGE
        self.assertIn('id="generation-collection-popover"', page)
        self.assertIn('aria-controls="generation-collection-popover"', page)
        self.assertIn('aria-expanded="false"', page)
        self.assertNotIn("generation-collection-modal", page)
        self.assertIn(".collection-field{grid-column:1/-1;position:relative", page)
        self.assertIn("#collection-add-open{display:inline-flex", page)
        self.assertIn("function closeCollectionPopover()", page)
        self.assertIn("button.addEventListener('click',()=>applyCollection(name))", page)
        self.assertIn("$('generation-collection-clear').addEventListener('click',()=>applyCollection(''))", page)

    def test_progress_text_includes_eta(self):
        page = studio.PAGE
        self.assertIn("function progressText(p,fallback)", page)
        self.assertIn("text+=' · ETA '+p.eta", page)
        self.assertIn("status.textContent=progressText(p)", page)
        self.assertIn("$('ptext').textContent=progressText(s.progress)", page)

    def test_flux3_edit_model_exposes_edit_metadata_and_klein_storage(self):
        code, _content_type, body = self.request("GET", "/api/models")
        self.assertEqual(code, 200)
        models = {item["id"]: item for item in json.loads(body)}
        edit = models["flux3-edit"]
        self.assertEqual(edit["defaults"], {"w": 1024, "h": 1024, "steps": 16})
        self.assertTrue(edit["image"])
        self.assertTrue(edit["requires_images"])
        self.assertEqual(edit["max_images"], 10)
        self.assertEqual(edit["storage_bytes"], models["flux3"]["storage_bytes"])
        self.assertEqual(edit["storage_status"], models["flux3"]["storage_status"])
        self.assertEqual(models["flux3"]["max_images"], 10)
        entry = next(model for model in studio.MODELS if model["id"] == "flux3-edit")
        self.assertEqual(entry["script"], ["scripts/sd.sh"])
        self.assertEqual(entry["env"], {"MODEL": "klein", "OFFLOAD": "1"})
        page = studio.PAGE
        self.assertIn("model.id==='flux3'||model.id==='flux3-edit'?'klein'", page)
        self.assertIn("const candidates=models.filter(m=>m.visible!==false&&m.image&&m.available)", page)

    def test_running_generation_keeps_details_logs_copy_and_cancel_controls(self):
        page = studio.PAGE
        for control in (
            'id="generation-details-toggle"',
            'id="generation-result"',
            'id="generation-log-details"',
            'id="copy-log"',
            'id="generation-running-cancel"',
            'id="generation-running-elapsed"',
        ):
            self.assertIn(control, page)
        self.assertIn("Generating · '+duration(s.elapsed||0)", page)
        self.assertIn("#generation-running-elapsed{display:inline-flex", page)
        self.assertIn("#generation-modal.is-generating #generation-running-meta{justify-content:space-between", page)
        self.assertIn("row-gap:14px;padding:12px 12px calc(24px + env(safe-area-inset-bottom))", page)
        self.assertIn("#generation-running-actions button{display:inline-flex;align-items:center;justify-content:center", page)
        self.assertIn("min-height:46px;padding:8px 10px;font-size:13px", page)
        self.assertIn("#state.running{display:inline-flex", page)
        self.assertIn("$('state').className=running?'running'", page)
        self.assertIn("generation-modal.is-generating.show-details #generation-main{display:block", page)
        self.assertIn("#generation-modal.is-generating{height:fit-content;min-height:0;max-height:90vh}", page)
        self.assertIn("$('generation-log-details').open=true", page)
        self.assertIn("$('snapshot-prompt').textContent='Prompt: '+(payload.prompt||'—')", page)
        self.assertIn("renderRunSnapshot(s.snapshot,snapshotModel,[])", page)
        self.assertIn("modal.animate(", page)
        self.assertIn("generationModal.classList.add('is-complete')", page)
        self.assertIn("if(s.state==='done'&&s.image&&prev==='running')", page)
        self.assertIn("if(modal.classList.contains('is-complete'))resetCompletedGenerationView()", page)
        self.assertIn("function resetCompletedGenerationView()", page)
        self.assertIn("if($('generation-modal').classList.contains('is-complete'))resetCompletedGenerationView();", page)
        self.assertIn("function openGenerationModal(showPreviousResult=false)", page)
        self.assertIn("if(modal.classList.contains('is-complete')&&!showPreviousResult)", page)
        self.assertIn("openGenerationModal(true)", page)
        self.assertIn("['Command / script',payload.runner||model?.runner||'Unknown']", page)
        self.assertIn('"runner": ", ".join(m.get("script", [])) if m["kind"] == "script"', Path(studio.__file__).read_text())

    def test_assets_cannot_be_attached_while_generation_is_running(self):
        page = studio.PAGE
        self.assertIn('id="assets-generation-notice"', page)
        self.assertIn("button.disabled=button.dataset.selectable!=='true'||(!isWebp&&running)", page)
        self.assertIn("if(await refreshAssetGenerationState()==='running')", page)
        self.assertIn("not added as generation references because a generation is running", page)

    def test_running_status_includes_generation_snapshot_and_serves_reference_preview(self):
        reference = self.outputs / "studio-input-test.png"
        reference.write_bytes(b"reference preview")
        run_id = "12345678-1234-1234-1234-123456789abc"
        keys = ("state", "run_id", "snapshot", "reference_paths", "started", "ended")
        with studio.LOCK:
            previous = {key: studio.JOB.get(key) for key in keys}
            studio.JOB.update(
                state="running", run_id=run_id, started=10, ended=0,
                snapshot={
                    "run_id": run_id, "model": "qwen", "prompt": "test prompt",
                    "references": [{
                        "name": "reference.png",
                        "url": "/api/generation-references/%s/0" % run_id,
                    }],
                },
                reference_paths=[str(reference)],
            )
        try:
            code, _content_type, body = self.request("GET", "/api/status")
            self.assertEqual(code, 200)
            status = json.loads(body)
            self.assertEqual(status["snapshot"]["prompt"], "test prompt")
            self.assertEqual(status["snapshot"]["references"][0]["name"], "reference.png")

            code, content_type, body = self.request(
                "GET", "/api/generation-references/%s/0" % run_id
            )
            self.assertEqual(code, 200)
            self.assertEqual(content_type, "image/png")
            self.assertEqual(body, b"reference preview")

            code, _content_type, _body = self.request(
                "GET", "/api/generation-references/aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa/0"
            )
            self.assertEqual(code, 404)
        finally:
            with studio.LOCK:
                studio.JOB.update(previous)

    def test_generation_queue_enqueue_reorder_and_cancel(self):
        import time
        from unittest.mock import patch
        _code, _ct, body = self.request("GET", "/api/models")
        available = next(
            (model["id"] for model in json.loads(body) if model["available"]), None
        )
        if not available:
            self.skipTest("no available model in this environment")
        self.store.save_notification_settings("local", {
            "telegram_enabled": True, "telegram_bot_token": "123456:ABCDEF",
            "telegram_chat_id": "424242", "email_enabled": False,
        })

        def status_queue():
            code, _ct, body = self.request("GET", "/api/status")
            self.assertEqual(code, 200)
            return json.loads(body)["queue"]

        with patch.object(studio, "_start_next_job", return_value=False), \
                patch.object(studio, "send_generation_notification") as notify:
            code, _ct, body = self.request(
                "POST", "/api/generate",
                {"model": available, "prompt": "first queued prompt"},
            )
            self.assertEqual(code, 200)
            first = json.loads(body)
            self.assertFalse(first["started"])
            self.assertEqual(first["position"], 1)
            code, _ct, body = self.request(
                "POST", "/api/generate",
                {"model": available, "prompt": "second queued prompt"},
            )
            self.assertEqual(code, 200)
            second = json.loads(body)
            self.assertEqual(second["position"], 2)
            queued = status_queue()
            self.assertEqual(
                [item["run_id"] for item in queued],
                [first["run_id"], second["run_id"]],
            )
            self.assertEqual(queued[0]["snapshot"]["prompt"], "first queued prompt")

            code, _ct, body = self.request(
                "POST", "/api/queue/reorder",
                {"run_ids": [second["run_id"], first["run_id"]]},
            )
            self.assertEqual(code, 200)
            self.assertEqual(
                [item["run_id"] for item in status_queue()],
                [second["run_id"], first["run_id"]],
            )
            code, _ct, _body = self.request(
                "POST", "/api/queue/reorder", {"run_ids": [first["run_id"]]},
            )
            self.assertEqual(code, 400)

            code, _ct, body = self.request(
                "POST", "/api/queue/cancel", {"run_id": second["run_id"]},
            )
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(body)["was"], "queued")
            self.assertEqual(
                [item["run_id"] for item in status_queue()], [first["run_id"]])
            for _ in range(40):
                if notify.call_count:
                    break
                time.sleep(0.05)
            notify.assert_called_once()
            self.assertEqual(notify.call_args[0][1], "cancelled")
            code, _ct, _body = self.request(
                "POST", "/api/queue/cancel",
                {"run_id": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"},
            )
            self.assertEqual(code, 404)
            code, _ct, _body = self.request(
                "POST", "/api/queue/retry", {"run_id": second["run_id"]},
            )
            self.assertEqual(code, 404)
            self.request(
                "POST", "/api/queue/cancel", {"run_id": first["run_id"]})
        self.assertEqual(status_queue(), [])
        page = studio.PAGE
        self.assertIn('id="generation-new-toggle"', page)
        self.assertIn('id="generation-queue-list"', page)
        self.assertIn("function renderQueue(s)", page)
        self.assertIn("#generation-modal.is-generating.show-form", page)
        self.assertIn("showForm?'Hide form':'New generation'", page)
        self.assertIn('aria-pressed="false" aria-controls="generation-main"', page)
        self.assertIn("#generation-modal.is-generating.show-form #generation-result{display:none!important}", page)
        self.assertIn("container.classList.toggle('is-standalone'", page)
        self.assertIn("#generation-queue.is-standalone{padding-top:12px}", page)

    def test_api_spec_docs_and_job_lookup(self):
        code, content_type, body = self.request("GET", "/api/openapi.json")
        self.assertEqual(code, 200)
        spec = json.loads(body)
        self.assertEqual(spec["openapi"], "3.1.0")
        self.assertIn("/api/generate", spec["paths"])
        self.assertIn("/api/queue/retry", spec["paths"])
        self.assertIn("/api/failed-generations", spec["paths"])
        self.assertIn("/api/jobs/{run_id}", spec["paths"])
        code, content_type, body = self.request("GET", "/api/docs")
        self.assertEqual(code, 200)
        self.assertIn("text/html", content_type)
        self.assertIn("/api/openapi.json", body.decode())
        self.assertIn('id="api-docs-link"', studio.PAGE)
        code, _ct, body = self.request(
            "GET", "/api/jobs/aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
        self.assertEqual(code, 404)
        config = {
            "model": "qwen", "backend": "local", "width": 768, "height": 768,
            "steps": 20, "cfg": 4.0, "extra": "", "edit_mode": False,
            "reference_count": 0, "reference_bytes": 0,
        }
        payload = {"snapshot": {"model": "qwen", "model_label": "Qwen",
                                "prompt": "job lookup prompt", "w": 768, "h": 768},
                   "meta": {"model": "qwen", "w": 768, "h": 768},
                   "cmd": ["true"], "env": {}, "out_path": ""}
        self.store.enqueue_generation_run(
            config, "local", payload, "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
        code, _ct, body = self.request(
            "GET", "/api/jobs/aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
        self.assertEqual(code, 200)
        job = json.loads(body)
        self.assertEqual(job["state"], "queued")
        self.assertEqual(job["snapshot"]["prompt"], "job lookup prompt")
        code, _ct, _body = self.request("GET", "/api/jobs/not-a-uuid")
        self.assertEqual(code, 400)

    def test_status_summary_is_lightweight_and_counts_the_queue(self):
        code, _ct, body = self.request("GET", "/api/status?summary=1")
        self.assertEqual(code, 200)
        summary = json.loads(body)
        self.assertEqual(summary["state"], "idle")
        self.assertEqual(summary["queue_count"], 0)
        self.assertIn("last_result", summary)
        self.assertIn("run_id", summary)
        self.assertNotIn("log", summary)
        self.assertNotIn("snapshot", summary)
        self.assertNotIn("queue", summary)
        config = {
            "model": "qwen", "backend": "local", "width": 768, "height": 768,
            "steps": 20, "cfg": 4.0, "extra": "", "edit_mode": False,
            "reference_count": 0, "reference_bytes": 0,
        }
        self.store.enqueue_generation_run(
            config, "local", {"snapshot": {"model": "qwen"}}, "summary-run-1")
        code, _ct, body = self.request("GET", "/api/status?summary=1")
        self.assertEqual(json.loads(body)["queue_count"], 1)
        page = studio.PAGE
        self.assertIn("watchRemoteGeneration", page)
        self.assertIn("setInterval(watchRemoteGeneration,5000)", page)
        self.assertIn("'/api/status?summary=1'", page)

    def test_failed_generations_list_and_lite_retry(self):
        import os
        import sys
        import time
        from unittest.mock import patch
        _code, _ct, body = self.request("GET", "/api/models")
        self.assertTrue(any(model["available"] for model in json.loads(body)))
        available = next(model["id"] for model in json.loads(body) if model["available"])
        runner = self.outputs / "failing_runner.py"
        runner.write_text("import sys\nsys.exit(3)\n")
        reference = self.outputs / "studio-input-lite.png"
        reference.write_bytes(b"reference bytes")
        config = {
            "model": available, "backend": "local", "width": 1024, "height": 768,
            "steps": 20, "cfg": 4.0, "extra": "", "edit_mode": False,
            "reference_count": 1, "reference_bytes": len(b"reference bytes"),
        }
        payload = {
            "cmd": [sys.executable, str(runner)],
            "env": dict(os.environ),
            "out_path": str(self.outputs / "lite-fail.png"),
            "meta": {
                "model": available, "prompt": "lite retry prompt", "neg": "",
                "w": 1024, "h": 768, "steps": 20, "seed": 9, "cfg": 4.0,
                "extra": "", "_run_id": "lite-failed-run", "_user_id": "local",
                "_input_paths": [str(reference)],
            },
            "snapshot": {"run_id": "lite-failed-run", "model": available,
                         "model_label": "Fake", "prompt": "lite retry prompt",
                         "w": 1024, "h": 768, "steps": 20, "seed": 9, "cfg": 4.0,
                         "extra": "", "collection": "", "references": []},
            "user_id": "local",
        }
        self.store.enqueue_generation_run(config, "local", payload, "lite-failed-run")
        historical = self.store.start_generation_run(config)
        self.store.finish_generation_run(historical, "failed", 12)
        previous_job = dict(studio.JOB)
        previous_last = dict(studio.LAST_RESULT)
        try:
            self.assertTrue(studio._start_next_job())
            deadline = time.time() + 10
            while time.time() < deadline:
                record = self.store.generation_run_record("lite-failed-run", "local")
                if record and record["state"] == "failed":
                    break
                time.sleep(0.05)
            self.assertEqual(record["state"], "failed")
            code, _ct, body = self.request("GET", "/api/failed-generations?limit=100")
            self.assertEqual(code, 200)
            failed = {item["run_id"]: item for item in json.loads(body)}
            self.assertTrue(failed["lite-failed-run"]["has_payload"])
            self.assertEqual(failed["lite-failed-run"]["snapshot"]["prompt"], "lite retry prompt")
            self.assertFalse(failed[historical]["has_payload"])
            code, _ct, _body = self.request(
                "POST", "/api/queue/retry",
                {"run_id": historical, "lite": True},
            )
            self.assertEqual(code, 404)
            with patch.object(studio, "_start_next_job", return_value=False):
                code, _ct, body = self.request(
                    "POST", "/api/queue/retry",
                    {"run_id": "lite-failed-run", "lite": True},
                )
            self.assertEqual(code, 200)
            lite_body = json.loads(body)
            self.assertTrue(lite_body["lite"])
            self.assertEqual(lite_body["retried_from"], "lite-failed-run")
            queued = self.store.queued_runs("local")
            self.assertEqual(len(queued), 1)
            lite_snapshot = queued[0]["payload"]["snapshot"]
            self.assertEqual(lite_snapshot["w"], 512)
            self.assertEqual(lite_snapshot["h"], 384)
            self.assertEqual(lite_snapshot["prompt"], "lite retry prompt")
        finally:
            with studio.LOCK:
                studio.JOB.update(previous_job)
                studio.LAST_RESULT.update(previous_last)
        page = studio.PAGE
        self.assertIn('id="failed-generations-open"', page)
        self.assertIn('id="failed-generations-modal"', page)
        self.assertIn("function loadFailedGeneration(item)", page)
        self.assertIn("id=\"lucide-gauge\"", page)

    def test_queue_worker_advances_through_persisted_items(self):
        import os
        import sys
        import time
        runner = self.outputs / "fake_runner.py"
        runner.write_text(
            "import sys\n"
            "open(sys.argv[1],'wb').write(bytes([137,80,78,71,13,10,26,10,"
            "0,0,0,0,73,69,78,68,174,66,96,130]))\n"
        )
        config = {
            "model": "qwen", "backend": "local", "width": 768, "height": 768,
            "steps": 20, "cfg": 4.0, "extra": "", "edit_mode": False,
            "reference_count": 0, "reference_bytes": 0,
        }
        outputs = []
        for index in (1, 2):
            out_path = self.outputs / ("queued-%d.png" % index)
            outputs.append(out_path)
            run_id = "queued-run-%d" % index
            payload = {
                "cmd": [sys.executable, str(runner), str(out_path)],
                "env": dict(os.environ),
                "out_path": str(out_path),
                "meta": {
                    "model": "qwen", "prompt": "queued %d" % index, "neg": "",
                    "w": 768, "h": 768, "steps": 20, "seed": None, "cfg": 4.0,
                    "extra": "", "_run_id": run_id, "_user_id": "local",
                    "_input_paths": [],
                },
                "snapshot": {"run_id": run_id, "model": "qwen",
                             "prompt": "queued %d" % index, "w": 768, "h": 768},
                "user_id": "local",
            }
            self.store.enqueue_generation_run(config, "local", payload, run_id)
        previous_job = dict(studio.JOB)
        previous_last = dict(studio.LAST_RESULT)
        try:
            self.assertTrue(studio._start_next_job())
            deadline = time.time() + 10
            while time.time() < deadline:
                with studio.LOCK:
                    state = studio.JOB["state"]
                    last_run = studio.LAST_RESULT.get("run_id")
                if state == "done" and last_run == "queued-run-2":
                    break
                time.sleep(0.05)
            else:
                self.fail("queue worker did not advance through both items")
        finally:
            with studio.LOCK:
                studio.JOB.update(previous_job)
                studio.LAST_RESULT.update(previous_last)
        for out_path in outputs:
            self.assertTrue(out_path.exists())
        self.assertEqual(self.store.queued_runs("local"), [])
        with self.store.connection() as conn:
            statuses = [
                row["status"] for row in conn.execute(
                    "SELECT status FROM generation_runs ORDER BY started_at,id"
                )
            ]
        self.assertEqual(statuses.count("succeeded"), 2)

    def test_failed_generation_is_retained_for_retry_and_dismiss(self):
        import os
        import sys
        import time
        runner = self.outputs / "failing_runner.py"
        runner.write_text("import sys\nsys.exit(3)\n")
        reference = self.outputs / "studio-input-keep.png"
        reference.write_bytes(b"reference bytes")
        config = {
            "model": "qwen", "backend": "local", "width": 768, "height": 768,
            "steps": 20, "cfg": 4.0, "extra": "", "edit_mode": False,
            "reference_count": 1, "reference_bytes": len(b"reference bytes"),
        }
        payload = {
            "cmd": [sys.executable, str(runner)],
            "env": dict(os.environ),
            "out_path": str(self.outputs / "will-fail.png"),
            "meta": {
                "model": "qwen", "prompt": "will fail", "neg": "",
                "w": 768, "h": 768, "steps": 20, "seed": None, "cfg": 4.0,
                "extra": "", "_run_id": "failed-run-1", "_user_id": "local",
                "_input_paths": [str(reference)],
            },
            "snapshot": {"run_id": "failed-run-1", "model": "qwen",
                         "prompt": "will fail", "w": 768, "h": 768},
            "user_id": "local",
        }
        self.store.enqueue_generation_run(config, "local", payload, "failed-run-1")
        previous_job = dict(studio.JOB)
        previous_last = dict(studio.LAST_RESULT)
        try:
            def wait_for_failed(ended_after=0):
                deadline = time.time() + 10
                while time.time() < deadline:
                    record = self.store.generation_run_record("failed-run-1", "local")
                    with self.store.connection() as conn:
                        row = conn.execute(
                            "SELECT ended_at FROM generation_runs WHERE id='failed-run-1'"
                        ).fetchone()
                    if record and record["state"] == "failed" and row["ended_at"] > ended_after:
                        return row["ended_at"]
                    time.sleep(0.05)
                self.fail("failed generation was not retained after running")
            self.assertTrue(studio._start_next_job())
            first_ended = wait_for_failed()
            self.assertTrue(reference.exists())
            items = self.store.queue_items("local")
            self.assertEqual(
                [(item["run_id"], item["state"]) for item in items],
                [("failed-run-1", "failed")],
            )
            self.assertEqual(
                items[0]["payload"]["snapshot"]["prompt"], "will fail")
            code, body = studio.retry_queue_item("failed-run-1", "local")
            self.assertEqual(code, 200)
            wait_for_failed(first_ended)
            self.assertTrue(reference.exists())
            code, body = studio.dismiss_queue_item("failed-run-1", "local")
            self.assertEqual(code, 200)
        finally:
            with studio.LOCK:
                studio.JOB.update(previous_job)
                studio.LAST_RESULT.update(previous_last)
        self.assertFalse(reference.exists())
        self.assertEqual(self.store.queue_items("local"), [])
        self.assertIsNone(self.store.generation_run_record("failed-run-1", "local"))

    def test_status_progress_handles_percent_only_lines(self):
        with studio.LOCK:
            previous = (studio.JOB["state"], list(studio.JOB["lines"]), studio.JOB["cur"])
            studio.JOB.update(
                state="running",
                lines=["  45%|\u2588\u2588\u2588\u2588| 1.2MB/s"],
                cur="",
            )
        try:
            payload = studio.status_payload()
            self.assertEqual(
                payload["progress"],
                {"label": "Downloading", "cur": 45, "total": 100, "eta": None},
            )
            summary = studio.status_payload(summary=True)
            self.assertEqual(summary["progress"]["total"], 100)
        finally:
            with studio.LOCK:
                studio.JOB.update(state=previous[0], lines=previous[1], cur=previous[2])

    def test_running_generation_can_be_cancelled_before_process_handle_is_ready(self):
        with studio.LOCK:
            previous = (studio.JOB["state"], studio.JOB["proc"], studio.JOB["cancelled"])
            studio.JOB.update(state="running", proc=None, cancelled=False)
        try:
            result = studio.cancel_job()
            self.assertEqual(result, {"ok": True, "pending": True})
            with studio.LOCK:
                self.assertTrue(studio.JOB["cancelled"])
        finally:
            with studio.LOCK:
                studio.JOB.update(
                    state=previous[0], proc=previous[1], cancelled=previous[2],
                )


if __name__ == "__main__":
    unittest.main()
