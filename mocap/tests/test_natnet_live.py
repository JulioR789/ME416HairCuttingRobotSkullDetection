import pytest

import natnet_live


def test_auto_client_ip_is_a_local_address():
    ip = natnet_live.resolve_client_ip("127.0.0.1", "auto")
    assert ip == "127.0.0.1"
    assert natnet_live.resolve_client_ip("127.0.0.1", "127.0.0.1") == "127.0.0.1"


def test_wrong_client_ip_gives_a_message_not_a_silent_exit():
    with pytest.raises(SystemExit) as e:
        natnet_live.resolve_client_ip("127.0.0.1", "203.0.113.7")   # TEST-NET, never local
    assert "not an address of this computer" in str(e.value.code)


def test_sdk_sys_exit_is_reported():
    """The SDK prints its socket error and calls sys.exit(1); that must reach the user."""
    class SdkThatExits:
        def set_server_address(self, a): pass
        def set_client_address(self, a): pass
        def set_use_multicast(self, m): pass
        def set_print_level(self, n): pass
        def run(self):
            natnet_live.SDK_MESSAGES.append("Unicast Socket Error: [WinError 10049]")
            raise SystemExit(1)

    live = natnet_live.LiveMocap("127.0.0.1", "127.0.0.1", client_factory=SdkThatExits)
    with pytest.raises(SystemExit) as e:
        live.start()
    assert "WinError 10049" in str(e.value.code)


def test_rigid_body_descriptions_are_captured_from_the_sdk_decoder():
    """request_rigid_body_descriptions wraps the SDK's private decoder and returns marker offsets."""
    from types import SimpleNamespace as NS

    class FakeSdk:
        NAT_REQUEST_MODELDEF = 4
        command_socket, server_ip_address, command_port = object(), "127.0.0.1", 1510

        def _NatNetClient__unpack_data_descriptions(self, data, size, major, minor):
            rb = NS(sz_name=b"FlowbeeBody", id_num=24,
                    rb_marker_list=[NS(pos=(0.01, 0.0, 0.0)), NS(pos=(0.0, -0.04, 0.0))])
            return 10, NS(rigid_body_list=[rb])

        def send_request(self, sock, cmd, s, addr):
            assert cmd == self.NAT_REQUEST_MODELDEF
            self._NatNetClient__unpack_data_descriptions(b"", 0, 4, 1)   # the SDK's command thread does this

    live = NS(client=FakeSdk())
    bodies = natnet_live.request_rigid_body_descriptions(live, timeout=0.5)
    assert bodies[24]["name"] == "FlowbeeBody"
    assert bodies[24]["markers_m"] == [(0.01, 0.0, 0.0), (0.0, -0.04, 0.0)]


def test_farthest_marker_is_the_default_tip():
    from pivot_calibrate import tip_from_marker_layout
    i, tip, d = tip_from_marker_layout([[10, 0, 0], [0, -40, 0], [5, 5, 5]])
    assert i == 1 and list(tip) == [0, -40, 0] and abs(d[1] - 40) < 1e-9
