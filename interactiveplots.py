import base64
from dash import Dash, dcc, html, Input, Output, no_update, callback
import plotly.graph_objects as go
import numpy as np
import os
import io



class InteractiveHeatmap:
    ''' Class to make interactive heatmaps; hover over a pixel to see e.g. rotation diagram, or a line fit.
        Implements a dropdown menu to select a source and a map.

        Init arguments:
        - `maps`: dict of dict of dict, which contain the maps for each property. E.g.
                maps = {'source1': {'linefluxes':{'(0,0) S(1)': np.ndarray, ...}, 'blueshifts':{...}, ...},
                        'source2': {...}
                        }
        - `image_path`: path to a folder that contains figures of png format(!) in subfolders of name `/{source_name}/{property}` with filenames `xpixel,ypixel`
                        E.g. folder contains `/source1/temperature/0,0.png` and `/source1/(0,0) S(1)/0,0.png` etc.
        - `source_coordinates`: dict with list of coordinates of each source and knots in tuples (ra, dec). E.g. 
                        {'source1': [(ra1, dec1), (ra2, dec2), ...], 'source2': [(...)], ...}
    '''

    def __init__(self, image_path:str, maps:dict, source_coordinates:dict=None) -> None:
        self.image_path = image_path
        self.maps = maps
        self.source_coordinates = source_coordinates

    def set_layout_params(self, kwargs_all:dict, kwargs_per_property:dict) -> None:
        ''' Set layout parameters for the figure to an attribute of the class, to be used in `go.Heatmap` and `update_layout`.
            `Kwargs_all` should contain kwargs for the whole figure, applicable to each plot's `update_layout`.
            `Kwargs_per_property` should contain kwargs for keys `heatmap` and `layout`.
            Example:
            kwargs_all = {width: 800, height: 800}
            kwargs_per_property = {heatmap: {property : ... }, layout: {property: {coloraxis_colorscale:'Reds'}} }
        '''
        
        # append kwargs_all to each property in kwargs_per_property
        for property in kwargs_per_property['layout'].keys():
            kwargs_per_property['layout'][property].update(kwargs_all)            # if coloraxis_cmid, coloraxis_cmin or coloraxis_cmax are not defined, set to default; percentile of 10 and 90

        self.layout_params = kwargs_per_property

    def get_layout_params(self, map_type:str, source_id:str, property:str) -> dict:
        ''' Get layout parameters for some map (e.g. S(1)), source (e.g. HH26) and property (e.g. lineflux, blueshift); set default values for undefined parameters'''

        if not hasattr(self, 'layout_params'):
            raise ValueError('No layout parameters defined, use set_layout_params first')
        kwargs_layout = self.layout_params['layout'][property].copy() # don't change the original dict, nanpercentile must be calculated for each map separately

        # if all three of cmid, cmin and cmax are not defined, set to default; percentile of 10 and 90
        if len(np.setdiff1d(['coloraxis_cmid', 'coloraxis_cmin', 'coloraxis_cmax'], list(kwargs_layout.keys()))) == 3:
            kwargs_layout['coloraxis_cmax'] = np.nanpercentile(self.maps[source_id][property][map_type],95)
            kwargs_layout['coloraxis_cmin'] = np.nanpercentile(self.maps[source_id][property][map_type],10)

        return {'heatmap': self.layout_params['heatmap'][property], 'layout': kwargs_layout}
    
    @staticmethod
    def image_to_html(pngfile:str) -> str:
        ''' Convert saved png file to html image tag '''
        data_uri = base64.b64encode(open(pngfile, 'rb').read()).decode('utf-8')
        img_tag = "data:image/png;base64, {0}".format(data_uri)
        return img_tag
    
    def make_heatmap(self, zdata:np.ndarray, **kwargs) -> go.Figure:
        ''' Make heatmap fig, supplied with z data. X and y data may be supplied through kwargs. '''

        fig = go.Figure(data=[go.Heatmap(z=zdata, 
                                         coloraxis = "coloraxis", 
                                         **kwargs) 
        ] )

        # empty hoverinfo; we will use a custom tooltip rather than plotly's default hoverinfo
        fig.update_traces(
            hoverinfo="none",
            hovertemplate=None,
        )

        return fig
    
    def add_source_coordinates(self, fig:go.Figure, source_id:str, map_type:str) -> go.Figure:
        ''' Add source coordinates to figure '''
        if self.source_coordinates is None:
            return fig
        
        ra = self.maps[source_id]['coordinates'][map_type].item()['ra'][0,:] # access using .item() because npzfile stores the dict as a numpy array
        dec = self.maps[source_id]['coordinates'][map_type].item()['dec'][:,0]

        # get source coordinates in pixel coordinates
        for coord_tuple in self.source_coordinates[source_id]:
            ra_source, dec_source = coord_tuple
            # convert to pixel coordinates
            if ra_source > 180: # ensure ra, dec are between -180 and 180
                ra_source -= 360
            if dec_source > 180:
                dec_source -= 360
            x = np.argmin(np.abs(ra-ra_source))
            y = np.argmin(np.abs(dec-dec_source))
            fig.add_trace(go.Scatter(x=[x], y=[y], mode='markers', marker=dict(color='green', size=10, symbol='x'), text='source or knot', hoverinfo='text'))
        
        # add legend to top left of plot so it doesn't overlap with colorbar
        fig.update_layout(legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01
        ))

        return fig

    def update_figure_layout(self, fig:go.Figure, **kwargs) -> go.Figure:
        ''' Update the layout of the figure '''
        fig.update_layout(**kwargs)
        return fig
      
    def make_app(self) -> Dash:
        ''' Make an app with a single graph, tooltip and dropdown menu '''

        app = Dash(__name__)
        # app layout has, respectively: dropdown menu for source, property and map, graph, tooltip, download button
        app.layout = html.Div(
            className="container",
            children=[
                dcc.Dropdown(list(self.maps.keys()), id="dropdown-sources", placeholder="Select a source"),
                dcc.Dropdown(id="dropdown-property", placeholder="Select a property"),
                dcc.Dropdown(id="dropdown-maps", placeholder="Select a map"),
                dcc.Graph(id="graph-5", clear_on_unhover=True),
                dcc.Tooltip(id="graph-tooltip-5", direction='bottom'),
                # html.A(
                    # html.Button("Download", id="download"),
                    # id="download-link",
                    # download="plot.html",
                    # href="",
                    # target="_blank",
                # ),
            ],
        )

        return app
    
    def dropdown_source_callback(self, app:Dash) -> Dash:
        ''' Callback to app for dropdown menu of sources '''

        @app.callback(
            Output("dropdown-property", "options"),
            Input("dropdown-sources", "value"),
        )
        def update_options(value):
            if not value:
                return no_update

            return [{"label": i, "value": i} for i in self.maps[value].keys()]

        return app
    
    def dropdown_property_callback(self, app:Dash) -> Dash:
        ''' Callback to app for dropdown menu of properties '''

        @app.callback(
            Output("dropdown-maps", "options"),
            Input("dropdown-property", "value"),
            Input("dropdown-sources", "value"),
        )
        def update_options(property, source_id):
            if not property:
                return no_update

            return [{"label": i, "value": i} for i in self.maps[source_id][property].keys()]

        return app
    
    def dropdown_maps_callback(self, app:Dash) -> Dash:
        ''' Callback to app for dropdown menu of maps'''

        @app.callback(
            Output("graph-5", "figure"),
            Input("dropdown-maps", "value"),
            Input("dropdown-property", "value"),
            Input("dropdown-sources", "value")
        )
        def update_figure(map_type, property, source_id):
            if map_type is None:
                return no_update

            kwargs_dict = self.get_layout_params(map_type, source_id, property)
            # update figure with new data
            zdata = self.maps[source_id][property][map_type]
            fig = self.make_heatmap(zdata, **kwargs_dict['heatmap'])
            fig = self.update_figure_layout(fig, **kwargs_dict['layout'])
            fig = self.add_source_coordinates(fig, source_id, map_type)

            # DISCLAIMER; this is the wackiest way to update the coordinates, but setting them directly in the heatmap doesn't work as then it's not possible to find back the right hover image easily.
            # a solution maybe is to set the coordinates and then look for the pixel in the hover_callback using argmin of the difference but that's also inefficient
            axis_stepsize = 5
            # the 'ra' and 'dec' in coords are the full grids, so we only need one axis to label in one direction (the other is the same for all pixels)
            dec = self.maps[source_id]['coordinates'][map_type].item()['dec']
            dec_steps = dec[:,0][::axis_stepsize]
            ra = self.maps[source_id]['coordinates'][map_type].item()['ra'] # access using .item() because npzfile stores the dict as a numpy array
            ra_physical = ra * np.cos(dec/180*np.pi) # convert to physical size
            ra_steps = ra_physical[0,:][::axis_stepsize]


            # convert to arcsec, and subtract the minimum so that the numbers are just relative
            fig.update_xaxes(tickvals=np.arange(1,zdata.shape[1]+1,axis_stepsize), ticktext=np.round((ra_steps-np.min(ra_steps))*3600,2), tickmode='array', tickangle=45, title='RA offset (arcsec)')
            fig.update_yaxes(tickvals=np.arange(1,zdata.shape[0]+1,axis_stepsize), ticktext=np.round((dec_steps-np.min(dec_steps))*3600,2), tickmode='array', tickangle=45, title='Dec offset (arcsec)')

            return fig
        
        return app

    def hover_callback(self, app:Dash) -> Dash:
        ''' Callback to app to implement tooltip that shows a png image when hovering over a pixel '''
        
        @app.callback(
            Output("graph-tooltip-5", "show"),
            Output("graph-tooltip-5", "bbox"),
            Output("graph-tooltip-5", "children"),
            Input("graph-5", "hoverData"),
            Input("dropdown-maps", "value"),
            Input("dropdown-property", "value"),
            Input("dropdown-sources", "value")
        )
        def display_hover(hoverData, map_type, property, source_id):
            if hoverData is None:
                return False, no_update, no_update

            hover_data = hoverData["points"][0]
            bbox = hover_data["bbox"]

            im_str = f'{self.image_path}/{source_id}/{map_type}/{hover_data["y"]},{hover_data["x"]}.png'
            if property == 'density': # I don't want to duplicate the rotation diagram images, so just go towards the stored temperature images
                name = f'Temperature_{map_type.split("_")[1]}_{map_type.split("_")[2]}'
                im_str = f'{self.image_path}/{source_id}/{name}/{hover_data["y"]},{hover_data["x"]}.png'
                
            # if not os.path.exists(f'{self.image_path}/{source_id}/{map_type}'):
                # raise ValueError(f'No folder {self.image_path}/{source_id}/{map_type} found')
            
            if not os.path.exists(im_str): # there is no image for this pixel
                return False, no_update, no_update
            
            if 'z' in hover_data.keys():
                if hover_data['z'] is not None:
                    boxtext = f"pixel value {hover_data['z']:.2e}" 
                else:
                    boxtext = "pixel value not defined"
            else:
                boxtext = "pixel value not defined"

    	    # convert png to html and add to tooltip; text can be added with html.P
            im_url = self.image_to_html(im_str)
            children = [
                html.Div([
                    html.P(boxtext),
                    html.Img(
                        src=im_url,
                        style={"width": "400px", 'display': 'block', 'margin': '0 auto'},
                    ),
                ])
            ]

            return True, bbox, children
        
        return app
    
    def run(self, **kwargs) -> None:
        ''' Run the app. Kwargs are passed to app.run() '''

        app = self.make_app()
        app = self.dropdown_source_callback(app)
        app = self.dropdown_property_callback(app)
        app = self.dropdown_maps_callback(app)
        app = self.hover_callback(app)
        app.run(**kwargs)


    
    ### Download button, sadly can't deal with callbacks in html so would only work to get static figure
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