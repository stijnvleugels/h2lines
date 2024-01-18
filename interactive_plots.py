import base64
from dash import Dash, dcc, html, Input, Output, no_update, callback
import plotly.graph_objects as go
import numpy as np

class InteractivePlots:

    

def image_to_html(pngfile):
    data_uri = base64.b64encode(open(pngfile, 'rb').read()).decode('utf-8')
    img_tag = "data:image/png;base64, {0}".format(data_uri)
    return img_tag


fig = go.Figure(data=[go.Heatmap(
    z=fit_Ts,
    colorscale='Reds',
)])

# set figure size
fig.update_layout(
    width=500,
    height=500,
)

fig.update_traces(
    hoverinfo="none",
    hovertemplate=None,
)

app = Dash(__name__)

app.layout = html.Div(
    className="container",
    children=[
        dcc.Graph(id="graph-5", figure=fig, clear_on_unhover=True),
        dcc.Tooltip(id="graph-tooltip-5", direction='bottom'),
    ],
)

@callback(
    Output("graph-tooltip-5", "show"),
    Output("graph-tooltip-5", "bbox"),
    Output("graph-tooltip-5", "children"),
    Input("graph-5", "hoverData"),
)
def display_hover(hoverData):
    if hoverData is None:
        return False, no_update, no_update

    # demo only shows the first point, but other points may also be available
    hover_data = hoverData["points"][0]
    bbox = hover_data["bbox"]

    im_str_base = r'C:\Users\stijn\Documents\jaar 2\MRP_extras\figures\rotationdiagram\perpixel_toS(3)\\'

    # pixels are counted in reverse order, so we need to flip the x and y coordinates
    xpixel = hover_data["y"]
    ypixel = hover_data["x"]

    im_str_variable = f'rotationdiagram{xpixel},{ypixel}.png'
    im_str = im_str_base + im_str_variable

    if not os.path.exists(im_str):
        return False, no_update, no_update

    im_url = image_to_html(im_str)
    children = [
        html.Div([
            html.Img(
                src=im_url,
                style={"width": "400px", 'display': 'block', 'margin': '0 auto'},
            ),
            html.P("rotation diagram!", style={'font-weight': 'bold'})
        ])
    ]

    return True, bbox, children

