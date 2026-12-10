import json
import tempfile
import unittest
from pathlib import Path

from studio_db import StudioStore


class StudioStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.outputs = root / "outputs"
        self.outputs.mkdir()
        self.vault = root / "prompt-vault.json"
        self.database = root / "data" / "studio.sqlite3"
        self.store = StudioStore(self.database, self.outputs, self.vault)

    def tearDown(self):
        self.temp.cleanup()

    def test_import_is_repeatable_and_preserves_legacy_files(self):
        image = self.outputs / "old.png"
        image.write_bytes(b"png bytes kept as-is")
        sidecar = self.outputs / "old.json"
        legacy = {
            "model": "qwen", "prompt": "test", "w": 512, "h": 512,
            "favorite": True, "tags": ["one"], "source_image_names": ["local.jpg"],
        }
        sidecar.write_text(json.dumps(legacy), encoding="utf-8")
        self.vault.write_text(json.dumps([{
            "id": "idea-1", "title": "Idea", "prompt": "A prompt", "created_at": 123,
        }]), encoding="utf-8")
        legacy_bytes = sidecar.read_bytes()
        image_bytes = image.read_bytes()
        vault_bytes = self.vault.read_bytes()

        self.store.initialize()
        self.store.initialize()

        items = self.store.gallery()
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["meta"]["prompt"], "test")
        self.assertTrue(items[0]["meta"]["favorite"])
        self.assertEqual(items[0]["meta"]["source_image_names"], ["local.jpg"])
        self.assertEqual(self.store.prompt_ideas()[0]["id"], "idea-1")
        updated = self.store.update_image("old.png", {"favorite": False, "tags": ["two"]})
        self.assertFalse(updated["favorite"])
        self.store.initialize()
        items = self.store.gallery()
        self.assertFalse(items[0]["meta"]["favorite"])
        self.assertEqual(items[0]["meta"]["tags"], ["two"])
        self.assertEqual(sidecar.read_bytes(), legacy_bytes)
        self.assertEqual(image.read_bytes(), image_bytes)
        self.assertEqual(self.vault.read_bytes(), vault_bytes)
        self.assertEqual(
            (self.database.parent / "legacy-backup" / sidecar.name).read_bytes(),
            legacy_bytes,
        )

    def test_uploaded_source_is_persisted_and_linked_to_output(self):
        self.store.initialize()
        output = self.outputs / "result.png"
        output.write_bytes(b"generated")
        upload = self.outputs / "upload-temp.jpg"
        upload.write_bytes(b"original exact bytes")
        self.store.register_generated_image(
            "result.png",
            {"model": "qwen", "prompt": "edited", "w": 512, "h": 512},
            [str(upload)], [None], ["camera.jpg"],
        )
        self.assertEqual(self.store.source_assets()[0]["use_count"], 1)

        result = self.store.gallery()[0]
        asset = result["meta"]["source_assets"][0]
        self.assertEqual(asset["name"], "camera.jpg")
        self.assertEqual(self.store.source_asset(asset["id"])[0].read_bytes(),
                         b"original exact bytes")
        self.assertEqual(result["meta"]["source_image_names"], ["camera.jpg"])
        self.store.delete_image_record("result.png")
        self.assertTrue(self.store.source_asset(asset["id"])[0].is_file())

    def test_generation_estimates_prefer_repeated_exact_configuration(self):
        self.store.initialize()
        config = {
            "model": "qwen", "backend": "local", "width": 768, "height": 768,
            "steps": 20, "cfg": 4.0, "extra": "", "edit_mode": False,
            "reference_count": 0, "reference_bytes": 0,
        }
        for seconds in (90, 120, 150):
            run_id = self.store.start_generation_run(config)
            self.store.finish_generation_run(run_id, "succeeded", seconds)
        other = dict(config, width=1024)
        run_id = self.store.start_generation_run(other)
        self.store.finish_generation_run(run_id, "succeeded", 180)

        exact = self.store.estimate_generation(config)
        self.assertEqual(exact["scope"], "configuration")
        self.assertEqual(exact["sample_count"], 3)
        self.assertEqual(exact["seconds"], 120)

        unseen = dict(config, width=1280)
        fallback = self.store.estimate_generation(unseen)
        self.assertEqual(fallback["scope"], "model")
        self.assertEqual(fallback["sample_count"], 4)
        self.assertEqual(fallback["seconds"], 135)

        failed = self.store.start_generation_run(unseen)
        self.store.finish_generation_run(failed, "failed", 600)
        self.assertEqual(self.store.estimate_generation(unseen)["seconds"], 135)

    def test_model_usage_statistics_aggregate_all_users_and_successful_durations(self):
        self.store.initialize()
        config = {
            "model": "qwen", "backend": "local", "width": 768, "height": 768,
            "steps": 20, "cfg": 4.0, "extra": "", "edit_mode": False,
            "reference_count": 0, "reference_bytes": 0,
        }
        first = self.store.start_generation_run(config)
        self.store.finish_generation_run(first, "succeeded", 40)
        with self.store.connection() as conn:
            conn.execute(
                "INSERT INTO users(id,username,is_local,created_at) VALUES(?,?,?,?)",
                ("another-user", "Another user", 0, 1),
            )
        second = self.store.start_generation_run(config, "another-user")
        self.store.finish_generation_run(second, "succeeded", 80)
        failed = self.store.start_generation_run(config, "another-user")
        self.store.finish_generation_run(failed, "failed", 500)

        stats = self.store.model_usage_statistics()["qwen"]
        self.assertEqual(stats["total_uses"], 3)
        self.assertEqual(stats["successful_uses"], 2)
        self.assertEqual(stats["average_seconds"], 60)

    def test_generation_run_history_survives_deleting_output_record(self):
        self.store.initialize()
        config = {
            "model": "qwen", "backend": "local", "width": 512, "height": 512,
            "steps": 8, "cfg": 4.0, "extra": "", "edit_mode": False,
            "reference_count": 0, "reference_bytes": 0,
        }
        run_id = self.store.start_generation_run(config)
        self.store.finish_generation_run(run_id, "succeeded", 42, "deleted.png")
        self.store.delete_image_record("deleted.png")
        estimate = self.store.estimate_generation(config)
        self.assertEqual(estimate["seconds"], 42)
        self.assertEqual(estimate["sample_count"], 1)

    def test_schema_v4_backfills_existing_successful_generation_timings(self):
        self.store.initialize()
        (self.outputs / "historic.png").write_bytes(b"generated")
        self.store.register_generated_image(
            "historic.png",
            {"model": "qwen", "prompt": "Historic", "w": 512, "h": 512,
             "steps": 8, "cfg": 4.0, "seconds": 75, "created": "2026-01-01T00:01:15+0000"},
        )
        with self.store.connection() as conn:
            conn.execute("DROP TABLE generation_runs")
            conn.execute("PRAGMA user_version = 4")

        self.store.initialize()
        estimate = self.store.estimate_generation({
            "model": "qwen", "backend": "local", "width": 512, "height": 512,
            "steps": 8, "cfg": 4.0, "extra": "", "edit_mode": False,
            "reference_count": 0,
        })
        self.assertEqual(estimate["seconds"], 75)
        self.assertEqual(estimate["scope"], "configuration")

    def test_asset_library_upload_is_independent_and_reused_by_generations(self):
        self.store.initialize()
        image_bytes = b"\xff\xd8\xffasset bytes"
        asset = self.store.create_source_asset("portrait.jpg", "image/jpeg", image_bytes)
        self.assertEqual(self.store.source_asset(asset["id"])[0].read_bytes(), image_bytes)
        self.assertEqual(self.store.source_assets()[0]["use_count"], 0)

        (self.outputs / "edited.png").write_bytes(b"generated result")
        temporary_upload = self.outputs / "request-upload.jpg"
        temporary_upload.write_bytes(image_bytes)
        self.store.register_generated_image(
            "edited.png", {"model": "qwen", "prompt": "edit"},
            [str(temporary_upload)], [None], ["portrait.jpg"], [asset["id"]],
        )
        result = self.store.gallery()[0]
        self.assertEqual(result["meta"]["source_assets"][0]["id"], asset["id"])
        self.assertEqual(self.store.source_assets()[0]["use_count"], 1)
        self.assertEqual(len(self.store.source_assets()), 1)
        self.store.delete_image_record("edited.png")
        self.assertEqual(self.store.source_assets()[0]["use_count"], 1)

    def test_deleting_used_asset_keeps_result_provenance_but_removes_bytes(self):
        self.store.initialize()
        image_bytes = b"\xff\xd8\xffasset bytes"
        asset = self.store.create_source_asset("portrait.jpg", "image/jpeg", image_bytes)
        (self.outputs / "edited.png").write_bytes(b"generated result")
        upload = self.outputs / "request-upload.jpg"
        upload.write_bytes(image_bytes)
        self.store.register_generated_image(
            "edited.png", {"model": "qwen", "prompt": "edit"},
            [str(upload)], [None], ["portrait.jpg"], [asset["id"]],
        )

        deleted = self.store.delete_source_asset(asset["id"])
        self.assertEqual(deleted["use_count"], 1)
        self.assertFalse(self.store.source_asset(asset["id"]))
        self.assertEqual(self.store.source_assets(), [])
        reference = self.store.gallery()[0]["meta"]["source_references"][0]
        self.assertEqual(reference["id"], asset["id"])
        self.assertTrue(reference["deleted"])
        self.assertTrue((self.outputs / "edited.png").is_file())

    def test_v1_database_migration_backfills_historical_asset_uses(self):
        self.store.initialize()
        image_bytes = b"\xff\xd8\xffasset bytes"
        asset = self.store.create_source_asset("portrait.jpg", "image/jpeg", image_bytes)
        (self.outputs / "first.png").write_bytes(b"generated")
        upload = self.outputs / "first-input.jpg"
        upload.write_bytes(image_bytes)
        self.store.register_generated_image(
            "first.png", {"model": "qwen", "prompt": "first"},
            [str(upload)], [None], ["portrait.jpg"], [asset["id"]],
        )

        with self.store.connection() as conn:
            conn.execute("DROP TRIGGER image_sources_increment_gallery_uses")
            conn.execute("DROP TRIGGER image_sources_increment_asset_uses")
            conn.execute("ALTER TABLE source_assets DROP COLUMN total_uses")
            conn.execute("ALTER TABLE source_assets DROP COLUMN deleted_at")
            conn.execute("ALTER TABLE images DROP COLUMN source_use_count")
            conn.execute("PRAGMA user_version = 1")

        self.store.initialize()
        self.assertEqual(self.store.source_assets()[0]["use_count"], 1)
        with self.store.connection() as conn:
            self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], 9)

        (self.outputs / "second.png").write_bytes(b"generated again")
        upload = self.outputs / "second-input.jpg"
        upload.write_bytes(image_bytes)
        self.store.register_generated_image(
            "second.png", {"model": "qwen", "prompt": "second"},
            [str(upload)], [None], ["portrait.jpg"], [asset["id"]],
        )
        self.assertEqual(self.store.source_assets()[0]["use_count"], 2)

    def test_generated_gallery_sources_keep_a_historical_usage_count(self):
        self.store.initialize()
        (self.outputs / "source.png").write_bytes(b"source")
        self.store.register_generated_image(
            "source.png", {"model": "qwen", "prompt": "source"},
        )
        (self.outputs / "edited.png").write_bytes(b"edited")
        input_image = self.outputs / "gallery-input.png"
        input_image.write_bytes(b"source")
        self.store.register_generated_image(
            "edited.png", {"model": "qwen", "prompt": "edit"},
            [str(input_image)], ["source.png"], ["source.png"],
        )
        source = next(item for item in self.store.gallery() if item["name"] == "source.png")
        self.assertEqual(source["meta"]["source_use_count"], 1)
        self.store.delete_image_record("edited.png")
        source = next(item for item in self.store.gallery() if item["name"] == "source.png")
        self.assertEqual(source["meta"]["source_use_count"], 1)

    def test_invalid_legacy_vault_stops_migration_without_changing_it(self):
        self.vault.write_text("{not-json", encoding="utf-8")
        original = self.vault.read_bytes()
        with self.assertRaises(RuntimeError):
            self.store.initialize()
        self.assertEqual(self.vault.read_bytes(), original)

    def test_metadata_download_and_prompt_crud_are_database_backed(self):
        self.store.initialize()
        (self.outputs / "result.png").write_bytes(b"generated")
        self.store.register_generated_image(
            "result.png", {"model": "qwen", "prompt": "test", "downloads": 4}
        )
        self.store.update_image(
            "result.png",
            {"favorite": True, "tags": ["portrait", "portrait"], "collection": "Ideas"},
        )
        meta, _ = self.store.get_image("result.png")
        self.assertTrue(meta["favorite"])
        self.assertEqual(meta["tags"], ["portrait", "portrait"])
        self.assertEqual(meta["collection"], "Ideas")
        _meta, count = self.store.increment_download("result.png")
        self.assertEqual(count, 5)
        with self.store.connection() as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM image_tags").fetchone()[0], 1)
            self.assertEqual(conn.execute("SELECT count(*) FROM image_collections").fetchone()[0], 1)
        idea = {
            "id": "saved-idea", "title": "A title", "prompt": "A prompt", "created_at": 456,
        }
        self.store.save_prompt_idea(idea)
        self.assertEqual(self.store.prompt_ideas(), [idea])
        self.assertTrue(self.store.delete_prompt_idea("saved-idea"))
        self.assertEqual(self.store.prompt_ideas(), [])

    def test_new_database_has_a_local_owner_and_keeps_orphan_metadata(self):
        sidecar = self.outputs / "missing-output.json"
        sidecar.write_text('{"tags":["preserved"]}', encoding="utf-8")
        self.store.initialize()
        with self.store.connection() as conn:
            user = conn.execute("SELECT id,is_local FROM users").fetchone()
            self.assertEqual((user["id"], user["is_local"]), ("local", 1))
            # A sidecar without a PNG is backed up, not silently discarded.
            self.assertTrue(
                (self.database.parent / "legacy-backup" / sidecar.name).exists()
            )

    def test_notification_secrets_are_per_user_and_blank_preserves_existing(self):
        self.store.initialize()
        self.store.save_notification_settings("local", {
            "telegram_enabled": True,
            "telegram_bot_token": "secret-token",
            "telegram_chat_id": "1234",
            "email_enabled": True,
            "smtp_password": "secret-password",
        })
        self.store.save_notification_settings("local", {
            "telegram_enabled": False,
            "telegram_bot_token": "",
            "telegram_chat_id": "5678",
            "email_enabled": False,
            "smtp_password": "",
        })
        local = self.store.notification_settings("local")
        self.assertEqual(local["telegram_bot_token"], "secret-token")
        self.assertEqual(local["smtp_password"], "secret-password")
        self.assertEqual(local["telegram_chat_id"], "5678")
        self.assertEqual(self.store.notification_settings("another")["telegram_bot_token"], "")

    def test_generation_queue_round_trip(self):
        self.store.initialize()
        config = {
            "model": "qwen", "backend": "local", "width": 768, "height": 768,
            "steps": 20, "cfg": 4.0, "extra": "", "edit_mode": False,
            "reference_count": 0, "reference_bytes": 0,
        }
        payload = {"snapshot": {"model": "qwen", "prompt": "queued prompt"},
                   "meta": {"model": "qwen", "w": 768, "h": 768}}
        self.assertEqual(
            self.store.enqueue_generation_run(config, "local", payload, "run-1"), 1)
        self.assertEqual(
            self.store.enqueue_generation_run(config, "local", payload, "run-2"), 2)
        queued = self.store.queued_runs("local")
        self.assertEqual([item["run_id"] for item in queued], ["run-1", "run-2"])
        self.assertEqual(queued[0]["payload"]["snapshot"]["prompt"], "queued prompt")
        self.assertEqual(self.store.next_queued_run()["run_id"], "run-1")
        self.assertTrue(self.store.mark_generation_running("run-1"))
        self.assertFalse(self.store.mark_generation_running("run-1"))
        self.assertEqual(self.store.next_queued_run()["run_id"], "run-2")
        cancelled = self.store.cancel_queued_run("run-2", "local")
        self.assertEqual(cancelled["snapshot"]["model"], "qwen")
        self.assertIsNone(self.store.cancel_queued_run("run-2", "local"))
        self.store.enqueue_generation_run(config, "local", payload, "run-3")
        self.store.enqueue_generation_run(config, "local", payload, "run-4")
        self.assertFalse(self.store.reorder_queued_runs("local", ["run-3"]))
        self.assertTrue(self.store.reorder_queued_runs("local", ["run-4", "run-3"]))
        self.assertEqual(
            [item["run_id"] for item in self.store.queued_runs("local")],
            ["run-4", "run-3"],
        )

    def test_hidden_models_round_trip(self):
        self.store.initialize()
        self.assertEqual(self.store.hidden_model_ids("local"), [])
        self.assertEqual(self.store.set_model_visible("local", "qwen", False), ["qwen"])
        self.assertEqual(self.store.set_model_visible("local", "qwen", False), ["qwen"])
        self.assertEqual(self.store.set_model_visible("local", "flux3", False), ["flux3", "qwen"])
        self.assertEqual(self.store.set_model_visible("local", "qwen", True), ["flux3"])


if __name__ == "__main__":
    unittest.main()
