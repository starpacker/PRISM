from scripts.v3_reallocate_t04_history import history_allocations


def test_fixed_forty_byte_contact_menu_preserves_the_two_frame_target_and_all_slots():
    assert set(history_allocations(1)) == {(2, 3), (3, 2), (4, 1)}
    assert set(history_allocations(2)) == {(2, 1, 2), (2, 2, 1), (3, 1, 1)}
