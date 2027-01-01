// CloudFront viewer-request function for the frontend bucket. The SvelteKit
// static build has no files for client-side routes such as /search or
// /preview/<id>, so any path whose last segment has no file extension is
// served the SPA entry point. www.<domain> is redirected to <domain>. Only
// attached to the default (non-/api) behavior.
function handler(event) {
  var request = event.request;
  var host = request.headers.host.value;
  if (host.startsWith('www.')) {
    var query = [];
    Object.keys(request.querystring).forEach(function (key) {
      var param = request.querystring[key];
      (param.multiValue || [param]).forEach(function (item) {
        query.push(key + '=' + item.value);
      });
    });
    return {
      statusCode: 301,
      statusDescription: 'Moved Permanently',
      headers: {
        location: { value: 'https://' + host.slice(4) + request.uri + (query.length ? '?' + query.join('&') : '') },
      },
    };
  }
  var lastSegment = request.uri.split('/').pop();
  if (lastSegment.indexOf('.') === -1) {
    request.uri = '/index.html';
  }
  return request;
}
