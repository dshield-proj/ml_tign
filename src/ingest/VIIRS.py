#
# Angel Farguell, WIRC (SJSU)
#

from __future__ import absolute_import
from ingest.sat_source import SatSource

class VIIRS(SatSource):
    """
    VIIRS (Visible Infrared Imaging Radiometer Suite) satellite source.
    """

    def __init__(self, arg):
        super(VIIRS, self).__init__(arg)

class SNPP(VIIRS):
    """
    S-NPP VIIRS (Visible Infrared Imaging Radiometer Suite) satellite source.
    """

    def __init__(self, arg):
        super(SNPP, self).__init__(arg)

    # instance variables
    id='SNPP'
    info_url='https://www.nasa.gov/mission_pages/NPP/mission_overview/index.html'
    info='S-NPP Visible Infrared Imaging Radiometer Suite (VIIRS)'
    prefix='VNP'
    geo_prefix='VNP03MOD'
    fire_prefix='VNP14'
    geo_nrt_prefix='VNP03MOD_NRT'
    fire_nrt_prefix='VNP14_NRT'
    # for searching collections https://search.earthdata.nasa.gov/search
    geo_collection_id='C2105092427-LAADS'
    fire_collection_id='C1392010612-LPDAAC_ECS'
    geo_nrt_collection_id='C1412085464-LANCEMODIS'
    fire_nrt_collection_id='C1538921885-LANCEMODIS'
    platform='S-NPP'
    geo_col='5200'
    fire_col='5200'
    geo_nrt_col='5200'
    fire_nrt_col='5000'

class SNPPHR(VIIRS):
    """
    High Resolution S-NPP VIIRS (Visible Infrared Imaging Radiometer Suite) satellite source.
    """

    def __init__(self, arg):
        super(SNPPHR, self).__init__(arg)

    # instance variables
    id='SNPPHR'
    info_url='https://www.nasa.gov/mission_pages/NPP/mission_overview/index.html'
    info='High Resolution S-NPP Visible Infrared Imaging Radiometer Suite (VIIRS)'
    prefix='VNPHR'
    geo_prefix='VNP03IMG'
    fire_prefix='VNP14IMG'
    geo_nrt_prefix='VNP03IMG_NRT'
    fire_nrt_prefix='VNP14IMG_NRT'
    # for searching collections https://search.earthdata.nasa.gov/search
    geo_collection_id='C1344460841-LAADS'
    fire_collection_id=None
    geo_nrt_collection_id='C1412839136-LANCEMODIS'
    fire_nrt_collection_id='C1344295580-LANCEMODIS'
    platform='S-NPP'
    geo_col='5200'
    fire_col='5000'
    geo_nrt_col='5200'
    fire_nrt_col='5200'

class NOAA20(VIIRS):
    """
    NOAA-20 VIIRS (Visible Infrared Imaging Radiometer Suite) satellite source.
    """

    def __init__(self, arg):
        super(NOAA20, self).__init__(arg)

    # instance variables
    id='NOAA20'
    info_url='https://ncc.nesdis.noaa.gov/NOAA-20/index.php'
    info='NOAA-20 Visible Infrared Imaging Radiometer Suite (VIIRS)'
    prefix='VJ1'
    geo_prefix='VJ103MOD'
    fire_prefix='VJ114'
    geo_nrt_prefix='VJ103MOD_NRT'
    fire_nrt_prefix='VJ114_NRT'
    # for searching collections https://search.earthdata.nasa.gov/search
    geo_collection_id='C2105084593-LAADS'
    fire_collection_id='C2545310869-LPCLOUD'
    geo_nrt_collection_id='C2208781576-LANCEMODIS'
    fire_nrt_collection_id=None
    platform='NOAA-20'
    geo_col='5201'
    fire_col='5200'
    geo_nrt_col='5201'
    fire_nrt_col=None

class NOAA20HR(VIIRS):
    """
    NOAA-20 VIIRS (Visible Infrared Imaging Radiometer Suite) satellite source.
    """

    def __init__(self, arg):
        super(NOAA20, self).__init__(arg)

    # instance variables
    id='NOAA20HR'
    info_url='https://ncc.nesdis.noaa.gov/NOAA-20/index.php'
    info='NOAA-20 Visible Infrared Imaging Radiometer Suite (VIIRS)'
    prefix='VJ1HR'
    geo_prefix='VJ103IMG'
    fire_prefix='VJ114IMG'
    # for searching collections https://search.earthdata.nasa.gov/search
    geo_nrt_prefix='VJ103IMG_NRT'
    fire_nrt_prefix='VJ114IMG_NRT'
    geo_collection_id='C2105086226-LAADS'
    fire_collection_id=None
    geo_nrt_collection_id='C2208793489-LANCEMODIS'
    fire_nrt_collection_id=None
    platform='NOAA-20'
    geo_col='5201'
    fire_col=None
    geo_nrt_col='5201'
    fire_nrt_col='5200'