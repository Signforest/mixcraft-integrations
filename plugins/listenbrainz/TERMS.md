# ListenBrainz scrobbling

When this plug-in is on, every track that enters your history (after a minute of play) is sent
to **api.listenbrainz.org**: its title, artist, album, length and ISRC, the time you started it,
and the name and version of the app. Nothing else about you or your library is sent.

ListenBrainz is run by the MetaBrainz Foundation. Your listens become part of your public
ListenBrainz profile and of the data MetaBrainz publishes; their terms and privacy policy apply
(https://metabrainz.org/privacy). You need your own user token from
https://listenbrainz.org/settings/ — enter it as the plug-in's `token` setting. It is stored
with your settings on this computer and sent only to api.listenbrainz.org.

Turning the plug-in off stops sending at once. Listens already sent stay on ListenBrainz;
delete them there.
