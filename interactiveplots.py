import base64
from dash import Dash, dcc, html, Input, Output, no_update, callback
import plotly.graph_objects as go
import numpy as np
import os
import io

class InteractiveHeatmap:
    ''' Class to make interactive heatmaps; hover over a pixel to see e.g. rotation diagram, or a line fit. '''

    def __init__(self, image_path:str) -> None:
        self.image_path = image_path

    @staticmethod
    def image_to_html(pngfile:str):
        ''' Convert saved png file to html image tag '''
        data_uri = base64.b64encode(open(pngfile, 'rb').read()).decode('utf-8')
        img_tag = "data:image/png;base64, {0}".format(data_uri)
        return img_tag
    
    def make_heatmap(self, zdata:np.ndarray, **kwargs):
        ''' Make heatmap fig, supplied with z data. X and y data may be supplied through kwargs. '''

        fig = go.Figure(data=[go.Heatmap(z=zdata, 
                                         coloraxis = "coloraxis", 
                                         **kwargs) 
        ] )

        # empty hoverinfo; we will use a custom tooltip
        fig.update_traces(
            hoverinfo="none",
            hovertemplate=None,
        )

        return fig

    def update_figure_layout(self, fig:go.Figure, **kwargs):
        ''' Update the layout of the figure '''
        fig.update_layout(**kwargs)
        return fig
      
    def make_app(self, fig:go.Figure):
        ''' Make an app with a single graph and a tooltip. '''

        app = Dash(__name__)
        app.layout = html.Div(
            className="container",
            children=[
                dcc.Graph(id="graph-5", figure=fig, clear_on_unhover=True),
                dcc.Tooltip(id="graph-tooltip-5", direction='bottom'),
                html.A(
                    html.Button("Download", id="download"),
                    id="download-link",
                    download="plot.html",
                    href="",
                    target="_blank",
                ),
            ],
        )

        return app
    
    def hover_callback(self, app:Dash):
        ''' Callback to app for hover data '''
        
        @app.callback(
            Output("graph-tooltip-5", "show"),
            Output("graph-tooltip-5", "bbox"),
            Output("graph-tooltip-5", "children"),
            Input("graph-5", "hoverData"),
        )
        def display_hover(hoverData):
            if hoverData is None:
                return False, no_update, no_update

            hover_data = hoverData["points"][0]
            bbox = hover_data["bbox"]

            im_str_variable = f'rotationdiagram{hover_data["x"]},{hover_data["y"]}.png'
            im_str = self.image_path + im_str_variable

            if not os.path.exists(im_str): # there is no image for this pixel
                return False, no_update, no_update

            im_url = self.image_to_html(im_str)
            children = [
                html.Div([
                    html.Img(
                        src=im_url,
                        style={"width": "400px", 'display': 'block', 'margin': '0 auto'},
                    ),
                    html.P("rotation diagram!", style={'font-weight': 'bold'}),
                ])
            ]

            return True, bbox, children
        
        return app
    
    def update_download_button(self, app:Dash, fig:go.Figure):
        ''' Update download button after hover '''

        @app.callback(
            Output("download-link", "href"),
            Input("graph-5", "figure"),
            Input("graph-tooltip-5", "show"),
            Input("graph-tooltip-5", "bbox"),
            Input("graph-tooltip-5", "children"),
        )
        def update_download_button(figure, show, bbox, children):
            if not show:
                return no_update
            
            download_link = self.write_to_html(fig)

            return download_link
        
        return app
    
    def add_download_button(self, app:Dash, fig:go.Figure):
        ''' Add download button to app '''

        # add callback to app for download button, that includes figure and tooltip
        @app.callback(
            Output("download-link", "href"),
            Input("graph-5", "figure"),
            Input("graph-tooltip-5", "show"),
            Input("graph-tooltip-5", "bbox"),
            Input("graph-tooltip-5", "children"),
        )
        def update_download_button(figure, show, bbox, children):
            # pass figure and tooltip to download button
            if not show:
                return no_update
            
            download_link = app.get_asset_url("plot.html")

            return download_link

        return app
    
    def run(self, zdata:np.ndarray, kwargs_dict:dict):
        ''' Run the app. Kwargs_dict should contain the kwargs `heatmap` and `layout`.'''

        fig = self.make_heatmap(zdata, **kwargs_dict['heatmap'])
        fig = self.update_figure_layout(fig, **kwargs_dict['layout'])
        app = self.make_app(fig)
        app = self.hover_callback(app)

        # app = self.add_download_button(app, fig)
        app.run(debug=True)



    def old_write_to_html(fig):
        buffer = io.StringIO()
        fig.write_html(buffer)
        html_bytes = buffer.getvalue().encode()
        encoded = base64.b64encode(html_bytes).decode()
        download = f"data:text/html;base64,{encoded}"
        return download