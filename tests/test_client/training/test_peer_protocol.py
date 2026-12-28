"""Protocol fixtures shared with the coordinator. No accelerator dependencies."""
import unittest

from crowdgpt.client.training import peer_protocol as protocol


def task():
    cc = dict(enabled=True, isSolo=False, cohortSize=2, cohortPosition=0, targetSeed=381,
              targetLocalSteps=250, targetBatchSize=2, targetAccumSteps=8,
              targetAutocast="bf16", targetOptimizer="adamw8bit", targetLr=0.0004,
              targetWarmupSteps=7, targetDeltaNetKernel="fla", targetDeltaCodec="sparse",
              targetSparseFrac=0.0625, controlCodec="v17-fp32-1", targetEngramCodec="q4",
              harmonizeMode="strict", deadlineInS=4200)
    md = dict(taskId="round_49_example", globalStep=4086, currentRound=49, createdAt=1001,
              modelVersion="v1.7", modelSize=123, engramParams=45,
              modelConfig=dict(architecture="CrowdV17", maxSeqLen=4096),
              weightFormat="bf16", shardConfig=dict(slot=0, total=2), crossCheck=cc,
              datasetConfig=dict(repoId="example/data", chunkIdx=92, subChunkSize=10485760,
                                 tokensPerSample=4097, tokenBytes=2),
              weights=dict(source="huggingface", format="bf16", repo="example/model",
                           revision="1"*40, step=4086, files={
                               "model": dict(size=246, sha256="2"*64),
                               "engram": dict(size=90, sha256="3"*64)}))
    md["asyncPeer"] = dict(protocol=protocol.PROTOCOL, role="trainer", mode="shadow",
                           recipe=protocol.recipe(md))
    return md


class PeerProtocolTests(unittest.TestCase):
    def test_legacy_and_opt_in(self):
        self.assertIsNone(protocol.assignment({}, opted_in=True))
        md = task()
        with self.assertRaises(ValueError):
            protocol.assignment(md, opted_in=False)
        self.assertEqual(protocol.assignment(md, opted_in=True), md["asyncPeer"])
        for bad in (None, {}, "shadow", True):
            with self.assertRaises(ValueError):
                protocol.assignment(dict(md, asyncPeer=bad), opted_in=True)

    def test_verifier_uses_same_recipe(self):
        md = task()
        self.assertEqual(md["asyncPeer"]["recipe"], "1b6f9cf6a1831f75264e34860e1275935b1c4ea603894b4acd19a3a38185200d")
        md["asyncPeer"]["role"] = "verifier"
        with self.assertRaises(ValueError):
            protocol.assignment(md, opted_in=True)
        md["shardConfig"]["slot"] = 1
        md["crossCheck"].update(cohortPosition=1, deadlineInS=1000)
        md["ticket"] = "other"
        md["weights"]["files"]["model"]["url"] = "new link"
        self.assertEqual(protocol.assignment(md, opted_in=True)["role"], "verifier")

    def test_reject_changed_recipe_or_missing_pins(self):
        for section, key, value in (
            ("asyncPeer", "protocol", "next"), ("asyncPeer", "mode", "invalid"),
            ("crossCheck", "isSolo", True), ("crossCheck", "targetSeed", 2),
            ("crossCheck", "targetWarmupSteps", 0), ("crossCheck", "targetLr", 0.0001),
            ("crossCheck", "targetAutocast", "fp32"), ("crossCheck", "cohortSize", 1),
            ("crossCheck", "targetOptimizer", "any"), ("crossCheck", "enabled", 1),
            ("crossCheck", "controlCodec", None), ("crossCheck", "targetLocalSteps", 0),
            ("crossCheck", "targetSparseFrac", 0.125), ("datasetConfig", "chunkIdx", 93),
            ("weights", "source", "coordinator"), ("weights", "revision", "main"),
            ("weights", "step", 4085), ("weights", "files", {}), ("modelConfig", "maxSeqLen", 2048),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                md = task()
                md[section][key] = value
                protocol.assignment(md, opted_in=True)
        md = task()
        md["weights"]["files"]["engram"].pop("sha256")
        with self.assertRaises(ValueError):
            protocol.recipe(md)

    def test_actual_execution_includes_partial_last_accumulation(self):
        cc = task()["crossCheck"]
        body = dict(actualSteps=250, actualSeed=381, actualBatchSize=2, optimizerSteps=32,
                    actualOptimizer="adamw8bit", actualAutocast="bf16", actualDeltaNetKernel="fla",
                    actualWarmupSteps=7, actualLr=0.0004, crossCheckUsed=True, accum=8,
                    controlCodec="v17-fp32-1")
        protocol.check_execution(cc, body)
        for key in body:
            with self.subTest(key=key), self.assertRaises(ValueError):
                protocol.check_execution(cc, {**body, key: None})
        for key, value in (("optimizerSteps", 31), ("accum", 4), ("actualSteps", 249),
                           ("actualBatchSize", 1), ("actualAutocast", "fp32"), ("crossCheckUsed", 1)):
            with self.assertRaises(ValueError):
                protocol.check_execution(cc, {**body, key: value})
