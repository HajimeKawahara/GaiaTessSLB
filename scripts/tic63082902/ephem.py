"""Get solar-system barycentric TESS positions for the FFI clock correction."""
from urllib.parse import urlencode
from .fetch import get


def main():
    for first,last in [(2499,2580), (3233,3287), (4054,4065)]:
        params=dict(format="json",COMMAND="'-95'",CENTER="'500@0'",OBJ_DATA="NO",
                    EPHEM_TYPE="VECTORS",VEC_TABLE="2",VEC_CORR="NONE",REF_PLANE="FRAME",
                    REF_SYSTEM="ICRF",OUT_UNITS="AU-D",CSV_FORMAT="YES",TIME_TYPE="TDB",
                    START_TIME=f"'JD{2457000+first}'",STOP_TIME=f"'JD{2457000+last}'",
                    STEP_SIZE="'1 h'")
        print(get(f"tess{first}.json","https://ssd.jpl.nasa.gov/api/horizons.api?"+urlencode(params)),flush=True)


if __name__=="__main__":
    main()
