from __future__ import annotations

from services.intelligence.geocoding import GeocodingResult, ReverseGeocoder


def test_reverse_geocoder_centroid_fallback() -> None:
    geocoder = ReverseGeocoder(timeout_seconds=0.1)  # Force quick offline fallback
    # Coordinates in Bojongloa Kaler / Kopo (-6.9389, 107.5889)
    res = geocoder.reverse_geocode(-6.9389, 107.5889)

    assert isinstance(res, GeocodingResult)
    assert res.district == "Bojongloa Kaler"
    assert "Kota Bandung" in res.formatted_address
    assert res.latitude == -6.9389


def test_reverse_geocoder_uses_provided_address_hint() -> None:
    geocoder = ReverseGeocoder()
    hint = "Jl. Asia Afrika No. 100, Kelurahan Braga, Sumur Bandung"
    res = geocoder.reverse_geocode(-6.9175, 107.6111, address_hint=hint)

    assert res.formatted_address == hint
    assert res.is_fallback is False
