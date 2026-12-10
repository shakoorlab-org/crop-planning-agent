"""Reader for the compact public weather packs shipped to the device.

A pack is a JSON header plus one binary file of little-endian int16 values in
tenths of a millimetre, laid out as [variable][grid cell][day]. Variables are
"rain" and "eto" (grass reference evapotranspiration). Standard library only.
"""
import array
import datetime as dt
import json
import os
import sys


def _date(s):
    return dt.datetime.strptime(s, "%Y-%m-%d").date()


class WeatherPack(object):
    def __init__(self, header_path):
        with open(header_path) as f:
            self.h = json.load(f)
        self.bin_path = os.path.join(os.path.dirname(header_path), self.h["file"])
        self.start = _date(self.h["start_date"])
        self.n_days = self.h["n_days"]
        self.end = self.start + dt.timedelta(days=self.n_days - 1)
        self.ncell = self.h["nlat"] * self.h["nlon"]

    def cell_index(self, lat, lon):
        h = self.h
        iy = int(round((lat - h["lat0"]) / h["dlat"]))
        ix = int(round((lon - h["lon0"]) / h["dlon"]))
        if not (0 <= iy < h["nlat"] and 0 <= ix < h["nlon"]):
            raise ValueError("location %.3f, %.3f is outside the weather pack region" % (lat, lon))
        return iy * h["nlon"] + ix

    def series(self, lat, lon):
        """Return (rain_mm, eto_mm) daily lists for the nearest grid cell."""
        cell = self.cell_index(lat, lon)
        out = []
        with open(self.bin_path, "rb") as f:
            for v in range(2):
                f.seek((v * self.ncell + cell) * self.n_days * 2)
                a = array.array("h")
                a.frombytes(f.read(self.n_days * 2))
                if sys.byteorder != "little":
                    a.byteswap()
                out.append([x * self.h["scale"] for x in a])
        return out[0], out[1]

    def index_of(self, date):
        return (date - self.start).days


def read_weather_csv(path):
    """Station file with a header row and columns: date, rain_mm, eto_mm."""
    days, rain, eto = [], [], []
    with open(path) as f:
        f.readline()
        for line in f:
            p = line.strip().split(",")
            if len(p) < 3:
                continue
            days.append(_date(p[0]))
            rain.append(float(p[1]))
            eto.append(float(p[2]))
    return days, rain, eto
