import csv
import random
from pathlib import Path

from config import SimConfig
from common.schemas import Packet
from security.attacks import AttackController, assign_malicious_nodes


ROOT = Path(__file__).resolve().parents[1] / "data/fixtures/m2"


def read(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_attack_cases_and_determinism():
    for row in read("attack_cases.csv"):
        cfg = SimConfig(
            num_nodes=2,
            malicious_fraction=1.0,
            attack=row["attack"],
            grayhole_loss=float(row["grayhole_loss"]),
            seed=42,
        )

        packet = Packet(1, 0, 1, int(row["time_s"]), 512)

        controller1 = AttackController(cfg)
        controller2 = AttackController(cfg)

        node_id = int(row["attacker"])
        time_s = int(row["time_s"])

        active = controller1.is_active(node_id, time_s)
        forward = controller1.should_forward(node_id, packet, time_s)

        assert active == bool(int(row["expected_active"]))
        assert forward == bool(int(row["expected_forward"]))

        assert controller2.is_active(node_id, time_s) == active
        assert controller2.should_forward(node_id, packet, time_s) == forward


def test_grayhole_decision_independent_of_call_order():
    cfg = SimConfig(
        num_nodes=3,
        malicious_fraction=1.0,
        attack="grayhole",
        grayhole_loss=0.5,
        seed=42,
    )

    packet_a = Packet(101, 0, 2, 0, 512)
    packet_b = Packet(202, 0, 2, 0, 512)

    controller1 = AttackController(cfg)
    controller2 = AttackController(cfg)

    result_a1 = controller1.should_forward(1, packet_a, 5)
    controller1.should_forward(1, packet_b, 5)

    controller2.should_forward(1, packet_b, 5)
    result_a2 = controller2.should_forward(1, packet_a, 5)

    assert result_a1 == result_a2


def test_on_off_attack_boundaries():
    cfg = SimConfig(
        num_nodes=3,
        malicious_fraction=1.0,
        attack="on_off",
        on_off_period_s=20,
        seed=42,
    )

    controller = AttackController(cfg)

    assert controller.is_active(1, 19) is True
    assert controller.is_active(1, 20) is False
    assert controller.is_active(1, 40) is True

def test_on_off_uses_configured_loss_probability():
    packet = Packet(303, 0, 2, 5, 512)

    forward_cfg = SimConfig(
        num_nodes=3,
        malicious_fraction=1.0,
        attack="on_off",
        grayhole_loss=0.0,
        on_off_period_s=20,
        seed=42,
    )

    drop_cfg = SimConfig(
        num_nodes=3,
        malicious_fraction=1.0,
        attack="on_off",
        grayhole_loss=1.0,
        on_off_period_s=20,
        seed=42,
    )

    forward_controller = AttackController(forward_cfg)
    drop_controller = AttackController(drop_cfg)

    assert forward_controller.is_active(1, 5) is True
    assert forward_controller.should_forward(1, packet, 5) is True

    assert drop_controller.is_active(1, 5) is True
    assert drop_controller.should_forward(1, packet, 5) is False

def test_assign_malicious_nodes_contract():
    node_ids = list(range(10))

    selected1 = assign_malicious_nodes(
        node_ids, 0.35, random.Random(42)
    )
    selected2 = assign_malicious_nodes(
        node_ids, 0.35, random.Random(42)
    )

    assert isinstance(selected1, set)
    assert len(selected1) == round(10 * 0.35)
    assert selected1.issubset(set(node_ids))
    assert selected1 == selected2

    assert assign_malicious_nodes(
        node_ids, 0.0, random.Random(42)
    ) == set()

    assert assign_malicious_nodes(
        node_ids, 1.0, random.Random(42)
    ) == set(node_ids)

