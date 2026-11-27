from pathlib import Path

import geopandas as gpd
import folium

from folium.plugins import Draw
from branca.element import MacroElement
from jinja2 import Template


def generate_bbox(aoi):
    """
    Generate a geographic bounding box from a polygon.

    Parameters
    ----------
    aoi : str, Path or geopandas.GeoDataFrame
        Polygon file or GeoDataFrame.

    Returns
    -------
    tuple
        Bounding box in EPSG:4326 as
        (min_lon, min_lat, max_lon, max_lat).
    """

    if isinstance(aoi, (str, Path)):
        gdf = gpd.read_file(aoi)

    elif isinstance(aoi, gpd.GeoDataFrame):
        gdf = aoi.copy()

    else:
        raise TypeError(
            "Provide a vector file or GeoDataFrame."
        )

    if gdf.crs is None:
        raise ValueError("Input has no defined CRS.")

    gdf = gdf[
        gdf.geometry.notna() &
        ~gdf.geometry.is_empty
    ]

    if gdf.empty:
        raise ValueError("No valid geometries found.")

    if not gdf.geom_type.isin(
        ["Polygon", "MultiPolygon"]
    ).all():
        raise ValueError("Input must contain polygons.")

    gdf = gdf.to_crs("EPSG:4326")

    return tuple(float(v) for v in gdf.total_bounds)


def draw_bbox(
    lon=0,
    lat=0,
    zoom=3,
    basemap="OpenStreetMap",
):
    """
    Interactively draw a bounding box on a Leaflet map.

    Parameters
    ----------
    lon : float
        Initial map centre longitude.
    lat : float
        Initial map centre latitude.
    zoom : int
        Initial zoom level.
    basemap : str
        Folium basemap.

    Returns
    -------
    folium.Map
        Interactive map with rectangle drawing tools
        and bounding box coordinate display.
    """

    m = folium.Map(
        location=[lat, lon],
        zoom_start=zoom,
        tiles=basemap,
        control_scale=True,
    )

    Draw(
        export=True,
        filename="bbox.geojson",
        draw_options={
            "rectangle": True,
            "polygon": False,
            "polyline": False,
            "circle": False,
            "circlemarker": False,
            "marker": False,
        },
        edit_options={
            "edit": False,
            "remove": True,
        },
    ).add_to(m)

    # Display bounding box coordinates
    bbox_control = MacroElement()

    bbox_control._template = Template("""
        {% macro script(this, kwargs) %}

        var map = {{ this._parent.get_name() }};

        var bboxControl = L.control({
            position: 'bottomleft'
        });

        bboxControl.onAdd = function(map) {
            var div = L.DomUtil.create('div');

            div.style.background = 'white';
            div.style.padding = '12px';
            div.style.borderRadius = '5px';

            div.innerHTML = `
                <b>Bounding box (EPSG:4326)</b><br>
                <input type="text"
                       id="bbox-value"
                       readonly
                       style="width:320px"
                       placeholder="Draw a rectangle">
            `;

            L.DomEvent.disableClickPropagation(div);

            return div;
        };

        bboxControl.addTo(map);

        map.on('draw:created', function(e) {

            var bounds = e.layer.getBounds();

            var bbox = [
                bounds.getWest(),
                bounds.getSouth(),
                bounds.getEast(),
                bounds.getNorth()
            ];

            var text = '(' + bbox.map(
                v => v.toFixed(6)
            ).join(', ') + ')';

            document.getElementById(
                'bbox-value'
            ).value = text;
        });

        map.on('draw:deleted', function(e) {
            document.getElementById(
                'bbox-value'
            ).value = '';
        });

        {% endmacro %}
    """)

    bbox_control.add_to(m)

    return m