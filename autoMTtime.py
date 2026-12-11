import os
import pandas as pd
import mttime
import numpy as np
from obspy.core import read, UTCDateTime, Stream, event
from obspy.core.event import Catalog, Event, Origin, Magnitude
from obspy.clients.fdsn import Client
from pathlib import Path
from obspy import read_inventory
from obspy.geodetics.base import gps2dist_azimuth
from obspy.core.util.attribdict import AttribDict
from telegram.ext import Application, CommandHandler, MessageHandler, filters
from obspy.taup import TauPyModel
import logging
import shutil
import matplotlib.pyplot as plt
import traceback
import subprocess
import glob
import re
import asyncio
from telegram.error import TimedOut

# Telegram Bot Token
TOKEN = '7942341365:AAGLyY5bpNaQXXvsUrHRMkBzjfPY3LBZjdY'

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("bot_logs.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Clean up any existing EPS files at startup
eps_files = glob.glob("*.eps")
for eps_file in eps_files:
    try:
        os.remove(eps_file)
        logger.info(f"Deleted {eps_file}")
    except Exception as e:
        logger.error(f"Failed to delete {eps_file}: {str(e)}")

# Parameters
time_before = 5
df_out_ts = 20  # Default ts, will be overridden per station
download_bool = True
IRIS_FDSN_URL = "http://service.iris.edu/fdsnws/"  # Explicit FDSNWS endpoint per SAGE doc
pre_filt = (0.004, 0.007, 10, 20)

# Utility Functions
async def start(update, context):
    try:
        logger.info("Received /start command")
        await update.message.reply_text(
            "Hello! I’m your moment tensor inversion bot.\n"
            "Send me earthquake info in this format:\n"
            "Info Gempa Mag:4.5 SR, 09-Mar-25 14:31:30 WIB, Lok:1.62 LU,99.15 BT (14 Km BaratLaut TAPANULISELATAN-SUMUT), Kedlmn:2 Km  ::BMKG\n"
            "I’ll process it and return the best moment tensor inversion result with plots."
        )
    except Exception as e:
        logger.error(f"Error in start: {str(e)}")
        raise

def parse_text_to_event(text):
    parts = text.replace("Info Gempa ", "").split(", ")
    mag_str = parts[0].split(":")[1].replace(" SR", "")
    magnitude = float(mag_str)
    time_str = parts[1]
    local_time = UTCDateTime.strptime(time_str, "%d-%b-%y %H:%M:%S WIB")
    origin_time = local_time - 7 * 3600  # WIB to UTC
    evid = origin_time.strftime("%Y%m%d%H%M%S")
    outdir = evid
    Path(outdir).mkdir(parents=True, exist_ok=True)
    loc_str = parts[2].split(" (")[0]
    lat_str, lon_str = loc_str.split(",")
    latitude = float(lat_str.replace("Lok:", "").replace(" LU", ""))
    longitude = float(lon_str.replace(" BT", ""))
    depth_str = parts[3].split(":")[1]
    depth = float(depth_str.replace(" Km", ""))
    origin = Origin(time=origin_time, latitude=latitude, longitude=longitude, depth=depth * 1000)  # km to m
    mag = Magnitude(mag=magnitude, magnitude_type="Mw")
    evt = Event(origins=[origin], magnitudes=[mag])
    evt.preferred_origin_id = origin.resource_id
    evt.preferred_magnitude_id = mag.resource_id
    evt.resource_id = event.ResourceIdentifier(id=evid)
    evt.preferred_origin().extra = {"catalog": {"value": "BMKG", "namespace": "custom"}}
    return evt, outdir, magnitude, latitude, longitude, depth

def extract_mtinv_summary(filename):
    try:
        with open(filename, 'r') as f:
            lines = f.readlines()
        summary_lines = []
        capture = False
        vr_line = None
        sections = [
            "Deviatoric Moment Tensor Inversion",
            "Moment Tensor Elements: Aki and Richards Cartesian Coordinates",
            "Harvard/CMT convention"
        ]
        current_section = None
        for line in lines:
            line = line.strip()
            if "Percent Variance Reduction" in line:
                vr_line = line
                continue
            if any(section in line for section in sections):
                capture = True
                current_section = line
                summary_lines.append(line)
                continue
            if capture and not line:
                capture = False
                if current_section == "Harvard/CMT convention":
                    break
            if capture:
                summary_lines.append(line)
        fault_plane_section = False
        final_summary = []
        for i, summary_line in enumerate(summary_lines):
            final_summary.append(summary_line)
            if "Fault Plane" in summary_line:
                fault_plane_section = True
            if fault_plane_section and "Fault Plane 2" in summary_line and vr_line:
                final_summary.append(vr_line)
                vr_line = None
        summary = "\n".join(final_summary)
        if vr_line:
            summary += f"\n{vr_line}"
        return summary
    except Exception as e:
        logger.error(f"Error parsing {filename}: {str(e)}")
        return f"Error reading {filename}: {str(e)}"

def convert_eps_to_png(eps_file, output_png, dpi=400):
    if not os.path.exists(eps_file):
        logger.error(f"EPS file not found: {eps_file}")
        return False
    cmd = ["convert", "-density", str(dpi), eps_file, output_png]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        logger.info(f"Successfully converted {eps_file} to {output_png} with DPI {dpi}")
        logger.debug(f"ImageMagick output: {result.stdout}")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to convert {eps_file}: {e.stderr}")
        return False
    except FileNotFoundError:
        logger.error("ImageMagick 'convert' command not found. Please install ImageMagick.")
        return False

async def process_earthquake(update, context):
    text_enter = update.message.text
    await update.message.reply_text("Checking for existing data...")
    catalog = Catalog(events=[parse_text_to_event(text_enter)[0]])
    evt, outdir, magnitude, evla, evlo, depth = parse_text_to_event(text_enter)
    
    await update.message.reply_text(f"Event parsed: Magnitude {magnitude}, Time {evt.preferred_origin().time}, Location ({evla}, {evlo}), Depth {depth} km")

    if magnitude >= 5:
        minradius = 0.5
        maxradius = 4
        freqmin = 0.01
        freqmax = 0.05
        time_after = 250
        npts = 200
        df_out_npts = 170
    else:
        minradius = 0.1
        maxradius = 2.0
        freqmin = 0.03
        freqmax = 0.07
        time_after = 200
        npts = 120
        df_out_npts = 100
    
    logger.info(f"Magnitude: {magnitude}, Using freqmin={freqmin}, freqmax={freqmax}, minradius={minradius}, maxradius={maxradius}, time_after={time_after}, npts={npts}, df_npts={df_out_npts}")

    origin_time = evt.preferred_origin().time
    starttime = origin_time - time_before
    endtime = origin_time + time_after
    evlo = evt.preferred_origin().longitude
    evla = evt.preferred_origin().latitude
    depth = evt.preferred_origin().depth / 1000  # m to km
    
    mseed_storage = Path(outdir) / "waveforms"
    stationxml_storage = Path(outdir) / "stations"
    mseed_storage.mkdir(parents=True, exist_ok=True)
    stationxml_storage.mkdir(parents=True, exist_ok=True)
    
    # Load existing waveform data from waveforms folder
    existing_files = list(mseed_storage.glob("*.mseed"))
    st = Stream()
    inventory = None

    if existing_files:
        logger.info(f"Found {len(existing_files)} existing MiniSEED files in {mseed_storage}")
        for mseed_file in existing_files:
            try:
                st += read(str(mseed_file))
                logger.debug(f"Loaded {mseed_file}: {st[-1].stats}")
            except Exception as e:
                logger.warning(f"Failed to read {mseed_file}: {str(e)}")
        
        if len(st) > 0:
            logger.info(f"Using {len(st)} traces from existing waveform data in {mseed_storage}")
            await update.message.reply_text(f"Using {len(st)} existing waveforms from {mseed_storage}...")
        else:
            logger.error(f"No valid traces loaded from {mseed_storage}")
            await update.message.reply_text(f"No valid waveform data found in {mseed_storage}. Aborting...")
            return
        
        # Load existing station metadata if available
        station_xml = stationxml_storage / "stations.xml"
        if station_xml.exists():
            try:
                inventory = read_inventory(str(station_xml), format="STATIONXML")
                logger.info(f"Loaded existing station metadata from {station_xml}")
            except Exception as e:
                logger.warning(f"Failed to read {station_xml}: {str(e)}")
                inventory = None
    else:
        # If no waveforms exist, download data
        await update.message.reply_text("No existing waveforms found. Downloading data...")
        try:
            bmkg_client = Client(BMKG_FDSN_URL, user=BMKG_USER, password=BMKG_PASSWORD)
            inventory = bmkg_client.get_stations(
                latitude=evla, longitude=evlo, minradius=minradius, maxradius=maxradius,
                network="IA", channel="SH*", starttime=starttime, endtime=endtime, level="response"
            )
            logger.info(f"Found {len(inventory.networks)} networks from BMKG")
            inventory.write(str(stationxml_storage / "stations.xml"), format="STATIONXML")
            st = Stream()
            for network in inventory:
                for station in network:
                    for channel in station:
                        try:
                            stream = bmkg_client.get_waveforms(
                                network=network.code, station=station.code, location=channel.location_code,
                                channel=channel.code, starttime=starttime, endtime=endtime
                            )
                            filename = f"{network.code}.{station.code}.{channel.location_code}.{channel.code}.mseed"
                            stream.write(str(mseed_storage / filename), format="MSEED")
                            st += stream
                        except Exception as e:
                            logger.warning(f"Failed to download waveform for {network.code}.{station.code}.{channel.code}: {str(e)}")
                            continue
            if len(st) == 0:
                logger.error("No waveform data downloaded from BMKG")
                await update.message.reply_text("No waveform data downloaded from BMKG. Aborting...")
                return
        except Exception as e:
            logger.warning(f"BMKG failed: {e}, trying IRIS FDSNWS...")
            iris_client = Client(IRIS_FDSN_URL)
            try:
                inventory = iris_client.get_stations(
                    latitude=evla, longitude=evlo, minradius=minradius, maxradius=maxradius,
                    network="IA", channel="BH*,HH*,SH*", starttime=starttime, endtime=endtime, level="response"
                )
                logger.info(f"Found {len(inventory.networks)} networks from IRIS")
                inventory.write(str(stationxml_storage / "stations.xml"), format="STATIONXML")
                st = Stream()
                for network in inventory:
                    for station in network:
                        for channel in station:
                            try:
                                stream = iris_client.get_waveforms(
                                    network=network.code, station=station.code, location=channel.location_code,
                                    channel=channel.code, starttime=starttime, endtime=endtime
                                )
                                filename = f"{network.code}.{station.code}.{channel.location_code}.{channel.code}.mseed"
                                stream.write(str(mseed_storage / filename), format="MSEED")
                                st += stream
                            except Exception as e:
                                logger.warning(f"Failed to download waveform for {network.code}.{station.code}.{channel.code}: {str(e)}")
                                continue
                if len(st) == 0:
                    logger.error("No waveform data downloaded from IRIS")
                    await update.message.reply_text("No waveform data downloaded from IRIS. Aborting...")
                    return
            except Exception as e:
                logger.error(f"IRIS FDSNWS failed: {str(e)}")
                await update.message.reply_text(f"Error downloading data from IRIS: {str(e)}")
                return

    # Preprocess and calculate SNR with P-wave-based windows
    logger.info(f"Processing {len(st)} traces from waveforms")
    st.detrend(type="linear")
    
    # Attempt response removal if inventory exists; otherwise skip it
    if inventory:
        try:
            st.remove_response(inventory=inventory, pre_filt=pre_filt, output="DISP", zero_mean=True)
        except Exception as e:
            logger.warning(f"Response removal failed: {str(e)}. Proceeding without it.")
    else:
        logger.info("No inventory available. Skipping response removal.")
    
    st.detrend(type="linear")
    st.detrend(type="demean")

    # Calculate SNR with P-wave-based windows
    taup_model = TauPyModel(model="iasp91")
    snr_dict = {}
    for tr in st.select(component="Z"):
        if inventory:
            try:
                meta = inventory.get_channel_metadata(tr.id)
                dist, az, baz = gps2dist_azimuth(evla, evlo, meta['latitude'], meta['longitude'])
            except Exception as e:
                logger.warning(f"No metadata for {tr.id}: {str(e)}. Skipping SNR for this trace.")
                continue
        else:
            # Placeholder distance/azimuth if no inventory; will be refined later
            dist = tr.stats.get('distance', 0)
            az = tr.stats.get('azimuth', 0)
            baz = tr.stats.get('back_azimuth', 0)
        
        tr.stats.distance = dist
        tr.stats.back_azimuth = baz
        
        dist_deg = dist / 111000 if dist > 0 else 1.0  # Default to 1° if unknown
        arrivals = taup_model.get_travel_times(source_depth_in_km=depth, distance_in_degree=dist_deg, phase_list=["P"])
        if not arrivals:
            logger.warning(f"No P-wave arrival calculated for {tr.id}. Skipping SNR.")
            continue
        p_arrival_time = origin_time + arrivals[0].time
        
        noise_window_start = p_arrival_time - 10
        noise_window_end = p_arrival_time - 1
        signal_window_start = p_arrival_time - 2
        signal_window_end = p_arrival_time + 4
        
        noise_tr = tr.copy().trim(noise_window_start, noise_window_end)
        signal_tr = tr.copy().trim(signal_window_start, signal_window_end)
        
        if len(noise_tr.data) > 0 and len(signal_tr.data) > 0:
            noise_rms = np.sqrt(np.mean(noise_tr.data**2))
            signal_rms = np.sqrt(np.mean(signal_tr.data**2))
            snr = signal_rms / noise_rms if noise_rms > 0 else 0
            station_key = f"{tr.stats.network}.{tr.stats.station}.{tr.stats.location}"
            snr_dict[station_key] = snr
            logger.debug(f"Station {station_key}: SNR={snr:.2f}, P-arrival={p_arrival_time}")
        else:
            logger.warning(f"Insufficient data for SNR calculation: {tr.id}")

    sorted_stations = [(sta, snr) for sta, snr in snr_dict.items() if snr > 3]
    sorted_stations = sorted(sorted_stations, key=lambda x: x[1], reverse=True)[:20]
    selected_stations = [sta for sta, _ in sorted_stations]

    min_stations = 5
    if len(selected_stations) < min_stations:
        sorted_stations = [(sta, snr) for sta, snr in snr_dict.items() if snr > 1][:20]
        selected_stations = [sta for sta, _ in sorted_stations]
        logger.warning(f"Only {len(selected_stations)} stations with SNR > 2. Relaxed criteria.")
        await update.message.reply_text(f"Warning: Only {len(selected_stations)} stations with SNR > 1 available.")

    if not selected_stations:
        await update.message.reply_text("No stations with SNR > 1. Aborting...")
        return

    logger.info(f"Selected {len(selected_stations)} stations with highest SNR: {selected_stations}")

    filtered_st = Stream()
    if inventory:
        filtered_inv = inventory.copy()
        for net in filtered_inv.networks[:]:
            for sta in net.stations[:]:
                station_key = f"{net.code}.{sta.code}.{sta.channels[0].location_code}"
                if station_key not in selected_stations:
                    net.stations.remove(sta)
                else:
                    for tr in st.select(network=net.code, station=sta.code, location=sta.channels[0].location_code):
                        filtered_st.append(tr)
            if not net.stations:
                filtered_inv.networks.remove(net)
    else:
        # Without inventory, filter stream based on station keys alone
        for tr in st:
            station_key = f"{tr.stats.network}.{tr.stats.station}.{tr.stats.location}"
            if station_key in selected_stations:
                filtered_st.append(tr)

    if len(filtered_st) == 0:
        await update.message.reply_text("No valid traces after SNR filtering. Aborting...")
        return

    st = filtered_st
    inventory = filtered_inv if inventory else None
    logger.info(f"Filtered to {len(st)} traces from {len(selected_stations)} stations")

    # SAC file generation and further processing
    sac_outdir = f"{outdir}/sac"
    Path(sac_outdir).mkdir(parents=True, exist_ok=True)
    
    for tr in st:
        if inventory:
            meta = inventory.get_channel_metadata(tr.id, tr.stats.starttime)
            dist, az, baz = gps2dist_azimuth(evla, evlo, meta['latitude'], meta['longitude'])
            elevation = meta['elevation']
        else:
            # Fallback values if no inventory
            dist = tr.stats.get('distance', 0)
            az = tr.stats.get('azimuth', 0)
            baz = tr.stats.get('back_azimuth', 0)
            elevation = 0
        
        omarker = origin_time - tr.stats.starttime
        tr.stats.distance = dist
        tr.stats.back_azimuth = baz
        sacd = AttribDict()
        sacd.stla = meta['latitude'] if inventory else 0  # Placeholder if no metadata
        sacd.stlo = meta['longitude'] if inventory else 0
        sacd.stel = elevation
        sacd.evla = evla
        sacd.evlo = evlo
        sacd.evdp = depth * 1000
        sacd.az = az
        sacd.baz = baz
        sacd.dist = dist / 1000
        sacd.o = 0
        sacd.b = -1 * omarker
        tr.stats.sac = sacd
    
    # Rotate to ZNE if inventory is available
    if inventory:
        try:
            st._rotate_to_zne(inventory, components=("ZNE", "Z12"))
        except Exception as e:
            logger.warning(f"Rotation to ZNE failed: {str(e)}. Proceeding without rotation.")
    
    netstaloccha = sorted(set(
        [(tr.stats.network, tr.stats.station, tr.stats.location, tr.stats.channel[:-1]) for tr in st]
    ))
    for net, sta, loc, cha in netstaloccha:
        traces = st.select(network=net, station=sta, location=loc, channel=f"{cha}[ZNE]")
        if len(traces) == 3 and inventory:
            traces.rotate(method="NE->RT")
        elif len(traces) != 3:
            for tr in traces:
                st.remove(tr)
    
    netstaloccha = set(
        [(tr.stats.network, tr.stats.station, tr.stats.location, tr.stats.channel[:-1], "ZRT",
          tr.stats.sac.dist, tr.stats.sac.az, tr.stats.sac.stlo, tr.stats.sac.stla) for tr in st.select(component="Z")]
    )
    header = ("network", "station", "location", "channel", "component", "distance", "azimuth", "longitude", "latitude")
    df2 = pd.DataFrame(netstaloccha, columns=header)
    df2 = df2.sort_values("distance")
    df2.to_csv(f"{outdir}/station.csv", index=False)
    logger.info(f"Stations available after filtering: {len(df2)}")
    
    for tr in st:
        tr.write(f"{sac_outdir}/{tr.id}", format="SAC")

    infile = f"{outdir}/datetime.csv"
    df = pd.DataFrame([{
        "evid": outdir,
        "origin": str(origin_time),
        "jdate": f"{origin_time.year}{origin_time.julday:03d}",
        "lon": evlo,
        "lat": evla,
        "depth": depth,
        "mw": magnitude,
        "auth": "BMKG"
    }])
    df.to_csv(infile, index=False)
    
    event_depth = df["depth"][0]
    depths = sorted([1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, round(event_depth)])
    target_depth = min(depths, key=lambda x: abs(x - event_depth))
    target_depth_str = f"{target_depth:.4f}"
    logger.info(f"Event depth: {event_depth} km, Selected target_depth: {target_depth_str} km")

    sacdir = sac_outdir
    dt = 1.0
    vred = 0
    p = 0 if vred == 0 else 1 / vred
    
    st = Stream()
    station_df = pd.read_csv(f"{outdir}/station.csv", dtype={"location": str}, na_filter=False)
    for _, row in station_df.iterrows():
        st += read(f"{sacdir}/{row.network}.{row.station}.{row.location}.{row.channel}[{row.component}]", format="SAC")
    
    st.filter("bandpass", freqmin=freqmin, freqmax=freqmax, corners=4, zerophase=True)
    st.taper(max_percentage=0.05)
    for tr in st:
        tr.decimate(factor=int(tr.stats.sampling_rate * dt), strict_length=False, no_filter=True)
        tr.resample(1/dt, strict_length=False, no_filter=True)
        tr.stats.sac.t1 = origin_time + p * (tr.stats.sac.dist)
        tr.trim(tr.stats.sac.t1 - time_before, tr.stats.sac.t1 + time_after, pad=True, fill_value=0)
        tr.data = 100 * tr.data  # m/s to cm/s
        tr.stats.sac.b = -1 * (origin_time - tr.stats.starttime)
        tr.stats.sac.o = 0
        sacout = f"{outdir}/{tr.id[:-4]}.{tr.id[-1]}.dat"
        tr.write(sacout, format="SAC")
    
    model = "gil7"
    green_dir = f"{outdir}/{model}"
    Path(green_dir).mkdir(parents=True, exist_ok=True)
    
    for depth in depths:
        dfile_out = f"{outdir}/dfile"
        with open(dfile_out, "w") as f:
            for _, row in station_df.iterrows():
                f.write(f"{row.distance:.0f} {dt:.2f} {npts:d} {0:d} {vred:.1f}\n")
        
        commands = [
            f"CPS_bin/hprep96 -M {model}.d -d {dfile_out} -HS {depth:.4f} -HR 0 -EQEX",
            "CPS_bin/hspec96",
            "CPS_bin/hpulse96 -D -i > file96",
            "CPS_bin/f96tosac -B file96"
        ]
        for cmd in commands:
            logger.info(f"Running: {cmd}")
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            if result.returncode != 0:
                logger.error(f"Command failed: {cmd}\nOutput: {result.stdout}\nError: {result.stderr}")
                await update.message.reply_text(f"Error in CPS tool: {cmd} failed with error: {result.stderr}")
                return
            logger.info(f"Command output: {result.stdout}")
        
        greens = ("ZDD", "RDD", "ZDS", "RDS", "TDS", "ZSS", "RSS", "TSS", "ZEX", "REX")
        for index, row in station_df.iterrows():
            for j, grn in enumerate(greens):
                sacin = f"B{index+1:03d}{j+1:02d}{grn}.sac"
                sacout = f"{green_dir}/{row.network}.{row.station}.{row.location}.{depth:.4f}"
                if not os.path.exists(sacin):
                    logger.error(f"File not found: {sacin}")
                    await update.message.reply_text(f"File not found: {sacin}. CPS tools may have failed.")
                    return
                tmp = read(sacin, format="SAC")
                tmp.filter('bandpass', freqmin=freqmin, freqmax=freqmax, corners=4, zerophase=True)
                tmp.write(f"{sacout}.{grn}", format="SAC")
        os.system("rm B*.sac")
    
    await update.message.reply_text(f"Generating synthetic seismograms for Event ID:{outdir} with {len(station_df)} selected stations")

    headers = dict(
        datetime=df["origin"][0], longitude=df["lon"][0], latitude=df["lat"][0],
        depth=",".join([f"{d:.4f}" for d in depths]), path_to_data=outdir, path_to_green=green_dir,
        green="herrmann", components="ZRT", degree=5, weight="distance", plot=0, correlate=0
    )
    frame = {"station": station_df[["network", "station", "location"]].apply(lambda x: ".".join(x), axis=1)}
    df_out = pd.DataFrame(frame)
    df_out[["distance", "azimuth"]] = station_df[["distance", "azimuth"]]
    df_out["ts"] = df_out_ts
    df_out["npts"] = df_out_npts
    df_out["dt"] = dt
    df_out["used"] = 1
    df_out[["longitude", "latitude"]] = station_df[["longitude", "latitude"]]
    with open("mtinv.in", "w") as f:
        for key, value in headers.items():
            f.write(f"{key:<15}{value}\n")
        f.write(df_out.to_string(index=False))
    
    config = mttime.Configure(path_to_file="mtinv.in")
    tdmt = mttime.Inversion(config=config)
    tdmt.invert()
    tdmt.write()

    await update.message.reply_text(f"Initial moment tensor inversion completed")

    def read_mtinv_file(filename):
        with open(filename, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        header_lines = []
        table_lines = []
        table_started = False
        for line in lines:
            if line.strip().startswith("station") or table_started:
                table_lines.append(line)
                table_started = True
            else:
                header_lines.append(line)
        return header_lines, table_lines
    
    def generate_ts_variations(df_out_ts):
        # Generate ts values from df_out_ts - 5 to df_out_ts + 5
        start = max(1, df_out_ts - 5)  # Ensure no negative or zero values
        end = df_out_ts + 5
        return list(range(start, end + 1))
    
    def create_new_mtinv_file(header_lines, table_lines, ts_values_dict, output_filename):
        new_table_lines = [table_lines[0]]
        for line in table_lines[1:]:
            parts = line.split()
            if len(parts) >= 9:
                station = parts[0]
                parts[3] = str(ts_values_dict.get(station, df_out_ts))
                new_table_lines.append(" ".join(parts) + "\n")
        new_content = header_lines + new_table_lines
        with open(output_filename, 'w', encoding='utf-8') as f:
            f.writelines(new_content)
    
    def run_inversion(input_file, output_dir=".", target_depth=target_depth_str):
        output_path = Path(output_dir)
        input_file = Path(input_file)
        ts_key = input_file.stem.replace("mtinv_", "")
        out_file = output_path / f"d{target_depth}.mtinv.out"
        unique_out_file = output_path / f"mtinv_{ts_key}_d{target_depth}.mtinv.out"
        try:
            logger.info(f"Running inversion for {input_file} with target_depth={target_depth}")
            with open(input_file, 'r') as f:
                logger.debug(f"Input file content:\n{f.read()}")
            config = mttime.Configure(path_to_file=str(input_file))
            logger.info(f"Configuration loaded: {config}")
            tdmt = mttime.Inversion(config=config)
            logger.info("Starting inversion...")
            tdmt.invert()
            logger.info("Inversion completed, writing output...")
            tdmt.write()
            # Check for any .mtinv.out files immediately after writing
            out_files = glob.glob(f"d*.mtinv.out")
            if out_files:
                for found_file in out_files:
                    if Path(found_file).name.startswith(f"d{target_depth}"):
                        logger.info(f"Found output file: {found_file}")
                        shutil.move(found_file, unique_out_file)
                        logger.info(f"Output renamed to {unique_out_file}")
                        return unique_out_file
                logger.warning(f"Expected d{target_depth}.mtinv.out but found {out_files}. Using first  match.")
                shutil.move(out_files[0], unique_out_file)
                return unique_out_file
            else:
                logger.warning(f"No .mtinv.out files generated for {input_file}. Dir contents:  {glob.glob('*')}")
                return None
        except Exception as e:
            logger.error(f"Error in inversion for {input_file}: {str(e)}\n{traceback.format_exc()}")
            return None

    def extract_station_vr(out_file):
        try:
            columns = ["station", "distance", "azimuth", "ts", "npts", "dt", "Z", "R", "T", "weights", "VR", "longitude", "latitude"]
            df = pd.read_csv(out_file, delim_whitespace=True, names=columns)
            df["VR"] = pd.to_numeric(df["VR"], errors="coerce")
            return df[["station", "VR"]].dropna()
        except Exception as e:
            logger.error(f"Error reading {out_file}: {e}")
            return pd.DataFrame(columns=["station", "VR"])

    await update.message.reply_text(f"Optimizing ts per station...")

    output_dir = "."
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    input_file = "mtinv.in"
    header_lines, table_lines = read_mtinv_file(input_file)
    ts_values = generate_ts_variations(df_out_ts)
    out_files = {}

    for ts in ts_values:
        mtinv_file = output_path / f"mtinv_ts{ts}.in"
        ts_dict = {line.split()[0]: ts for line in table_lines[1:]}
        create_new_mtinv_file(header_lines, table_lines, ts_dict, mtinv_file)
        logger.info(f"Generated {mtinv_file}")
        out_file = run_inversion(mtinv_file, output_dir)
        if out_file:
            out_files[ts] = out_file

    station_vr_dict = {}
    for ts, out_file in out_files.items():
        vr_df = extract_station_vr(out_file)
        for _, row in vr_df.iterrows():
            station = row["station"]
            vr = row["VR"]
            if station not in station_vr_dict or vr > station_vr_dict[station]["vr"]:
                station_vr_dict[station] = {"ts": ts, "vr": vr}

    best_ts_dict = {station: data["ts"] for station, data in station_vr_dict.items()}
    best_mtinv_file = output_path / f"best_mtinv_depth{target_depth_str}_ts_per_station.in"
    create_new_mtinv_file(header_lines, table_lines, best_ts_dict, best_mtinv_file)
    logger.info(f"Generated {best_mtinv_file} with optimal ts per station")

    def refine_mtinv_with_vr(input_file, vr_threshold, output_file):
        columns = ["station", "distance", "azimuth", "ts", "npts", "dt", "Z", "R", "T", "weights", "VR", "longitude", "latitude"]
        df = pd.read_csv(input_file, delim_whitespace=True, names=columns)
        df["VR"] = pd.to_numeric(df["VR"], errors="coerce")
        df = df[df["VR"] > vr_threshold]
        df = df[["station", "distance", "azimuth", "ts", "npts", "dt", "Z", "longitude", "latitude"]]
        df.rename(columns={"Z": "used"}, inplace=True)
        df.to_csv(output_file, sep="\t", index=False)
        return len(df)

    async def process_and_update_mtinv(input_file, update, context, target_depth="target_depth_str"):
        output_dir = "."  # Define output_dir if not passed; adjust as needed
        config = mttime.Configure(path_to_file=str(input_file))
        tdmt = mttime.Inversion(config=config)
        tdmt.invert()
        tdmt.write()
    
        await update.message.reply_text(f"Running initial inversion and filtering stations with VR > 30...")
        out_file_vr30 = run_inversion(input_file, output_dir)
        if not out_file_vr30:
            await update.message.reply_text("Error in initial inversion. Aborting...")
            return
    
        temp_file = "temp_vr30.txt"
        remaining_stations_vr30 = refine_mtinv_with_vr(out_file_vr30, 30, temp_file)
        if remaining_stations_vr30 == 0:
            await update.message.reply_text("No stations with VR > 30. Aborting... ")
            await update.message.reply_text("Please recheck the Event Origin Time.")
            return
    
        target_file = "mtinv_vr30.in"
        with open(input_file, "r", encoding="utf-8") as tf:
            lines = tf.readlines()
        with open(temp_file, "r", encoding="utf-8") as sf:
            source_content = sf.readlines()
        if len(lines) > 11:
            lines = lines[:12] + source_content  # Headers are typically 11 lines + 1 blank
        with open(target_file, "w", encoding="utf-8") as tf:
            tf.writelines(lines)
    
        await update.message.reply_text(f"Inversion with VR > 30 completed ({remaining_stations_vr30}   stations). Now testing VR > 50...")
        config = mttime.Configure(path_to_file=target_file)
        tdmt = mttime.Inversion(config=config)
        tdmt.invert()
        tdmt.write()
    
        out_file_vr50 = run_inversion(target_file, output_dir)
        if out_file_vr50:
            temp_file_vr50 = "temp_vr50.txt"
            remaining_stations_vr50 = refine_mtinv_with_vr(out_file_vr50, 50, temp_file_vr50)
            
            if remaining_stations_vr50 < 4:  # Check if fewer than 5 stations have VR > 50
                await update.message.reply_text(f"Only {remaining_stations_vr50} stations with VR > 50.     Reverting to VR > 30 result with {remaining_stations_vr30} stations.")
                final_file = out_file_vr30
            else:
                await update.message.reply_text(f"Found {remaining_stations_vr50} stations with VR > 50.    Proceeding with final inversion...")
                target_file_final = "mtinv_final.in"
                with open(target_file, "r", encoding="utf-8") as tf:
                    lines = tf.readlines()
                with open(temp_file_vr50, "r", encoding="utf-8") as sf:
                    source_content = sf.readlines()
                if len(lines) > 11:
                    lines = lines[:12] + source_content
                with open(target_file_final, "w", encoding="utf-8") as tf:
                    tf.writelines(lines)
    
                # Run final inversion with all VR > 50 stations (no hard limit to 4)
                config = mttime.Configure(path_to_file=target_file_final)
                tdmt = mttime.Inversion(config=config)
                tdmt.invert()
                tdmt.write()
    
                final_file = f"d{target_depth}.mtinv.out"
                if os.path.exists(final_file):
                    shutil.move(final_file, f"mtinv_final_d{target_depth}.mtinv.out")
                    final_file = f"mtinv_final_d{target_depth}.mtinv.out"
                else:
                    await update.message.reply_text("Error in final VR > 50 inversion. Reverting to VR > 30 result.")
                    final_file = out_file_vr30
        else:
            await update.message.reply_text("Error in VR > 50 inversion. Using VR > 30 result.")
            final_file = out_file_vr30

        # Generate and Convert Plots
        logger.info("Generating waveform plot...")
        tdmt.plot(view="waveform", option="preferred", show=False)
        eps_files = glob.glob(f"bbwaves.d*.00.eps")
        if eps_files:
            eps_file = eps_files[0]
            success = convert_eps_to_png(eps_file, "waveform.png", dpi=400)
            if not success:
                await update.message.reply_text("Error converting waveform EPS to PNG")
        else:
            logger.error(f"No bbwaves.d*.eps files found")
            await update.message.reply_text("Error: No waveform EPS file found")
        plt.close()
    
        logger.info("Generating depth plot...")
        tdmt.plot(view="depth", show=False)
        depth_eps = "depth.bbmw.eps" 
        if os.path.exists(depth_eps):
            success = convert_eps_to_png(depth_eps, "depth.png", dpi=400)
            if not success:
                await update.message.reply_text("Error converting depth EPS to PNG")
        else:
            logger.error(f"{depth_eps} not found")
            await update.message.reply_text("Error: Depth EPS file not found")
        plt.close()
    
        logger.info("Generating map plot...")
        tdmt.plot(view="map", show=False)
        map_eps = "map.eps"
        if os.path.exists(map_eps):
            success = convert_eps_to_png(map_eps, "map.png", dpi=400)
            if not success:
                await update.message.reply_text("Error converting map EPS to PNG")
        else:
            logger.error(f"{map_eps} not found")
            await update.message.reply_text("Error: Map EPS file not found")
        plt.close()
    
    # Check for bbwaves.d*.00.eps files and extract depth
        eps_files = glob.glob("bbwaves.d*.00.eps")
        if eps_files:
            # Extract depth from the first matching EPS file
            eps_file = eps_files[0]  # e.g., "bbwaves.d20.0000.00.eps"
            depth_match = re.search(r"d(\d+\.\d+)", eps_file)
            if depth_match:
                depth = depth_match.group(1)  # e.g., "20.0000"
                mtinv_file = f"d{depth}.mtinv.out"
                if os.path.exists(mtinv_file):
                    # Extract and send summary
                    summary = extract_mtinv_summary(mtinv_file)
                    if len(summary) > 4096:  # Telegram message limit
                        for i in range(0, len(summary), 4096):
                            await update.message.reply_text(summary[i:i+4096])
                    else:
                        await update.message.reply_text(summary)
                else:
                    await update.message.reply_text(f"Could not find {mtinv_file}")
            else:
                await update.message.reply_text("Could not extract depth from EPS filename")
        else:
            await update.message.reply_text("No bbwaves.d*.00.eps files found")
    
        await update.message.reply_text(f"Final inversion completed for {outdir}. Sending results...")
    
        async def send_photo_with_retry(file_path, caption, retries=3, delay=2):
            for attempt in range(retries):
                try:
                    with open(file_path, "rb") as f:
                        logger.info(f"Attempt {attempt + 1}/{retries}: Sending {file_path} to Telegram...")
                        await update.message.reply_photo(f, caption=caption)
                        logger.info(f"Successfully sent {file_path}")
                        return True
                except TimedOut as err:
                    logger.warning(f"Timeout sending {file_path}: {str(err)}. Retrying after {delay} seconds...")
                    if attempt < retries - 1:
                        await asyncio.sleep(delay)
                except FileNotFoundError:
                    logger.error(f"Failed to send {file_path}: File not found")
                    await update.message.reply_text(f"Error: {file_path} not generated")
                    return False
                except Exception as e:
                    logger.error(f"Unexpected error sending {file_path}: {str(e)}")
                    await update.message.reply_text(f"Error sending {file_path}: {str(e)}")
                    return False
            logger.error(f"Failed to send {file_path} after {retries} attempts due to timeout")
            await update.message.reply_text(f"Error: Failed to send {file_path} after {retries} attempts (timeout)")
            return False
    
        for png_file, caption in [
            ("waveform.png", "Waveform Fit"),
            ("depth.png", "Depth Sensitivity"),
            ("map.png", "Station Map")
        ]:
            file_path = os.path.join(".", png_file)
            await send_photo_with_retry(file_path, caption, retries=3, delay=2)
            await asyncio.sleep(2)
    
        inversion_dir = Path(outdir) / "inversion_result"
        inversion_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created inversion result directory: {inversion_dir}")
    
        file_patterns = [
            "mtinv*.in", "*.mtinv.out", "*.eps", "*.png", "*.txt"
        ]
        for pattern in file_patterns:
            files = glob.glob(pattern)
            for file in files:
                try:
                    shutil.move(file, inversion_dir / os.path.basename(file))
                    logger.info(f"Moved {file} to {inversion_dir}")
                except Exception as e:
                    logger.error(f"Failed to move {file}: {str(e)}")
                    await update.message.reply_text(f"Error moving {file} to inversion folder: {str(e)}")
    
        await update.message.reply_text(f"All inversion files saved to {inversion_dir}")

    await process_and_update_mtinv(best_mtinv_file, update, context, target_depth=target_depth_str)

async def handle_message(update, context):
    text = update.message.text
    if "Info Gempa" in text:
        await process_earthquake(update, context)
    else:
        await update.message.reply_text("Please send earthquake info in the correct format. Use /start for help.")

async def error(update, context):
    error_msg = f"Update {update} caused error: {context.error}\n{traceback.format_exc()}"
    logger.error(error_msg)
    if update and update.message:
        await update.message.reply_text(f"An error occurred: {str(context.error)}")

def main():
    application = Application.builder().token(TOKEN).build()
    application.add_handler(CommandHandler("start", start))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    application.add_error_handler(error)
    logger.info("Bot started!")
    application.run_polling()

if __name__ == "__main__":
    main()