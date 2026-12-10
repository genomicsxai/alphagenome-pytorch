gRPC Serving
============

This page shows how to run the local gRPC server and query it using the
official ``alphagenome`` Python client classes.

Install
-------

Install the package with serving dependencies:

.. code-block:: bash

   cd /path/to/alphagenome-torch
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -U pip
   pip install -e ".[serving]"

Start gRPC Server
-----------------

Run the local serving process:

.. code-block:: bash

   cd /path/to/alphagenome-torch
   source .venv/bin/activate
   agt serve \
     --weights /ABS/PATH/model.pth \
     --fasta /ABS/PATH/hg38.fa \
     --track-metadata /ABS/PATH/track_metadata.parquet \
     --device cuda \
     --host 127.0.0.1 \
     --grpc-port 50051

Remote Access (SSH Tunnel)
--------------------------

If the server runs on a remote machine, tunnel the gRPC port:

.. code-block:: bash

   ssh -N -L 50051:127.0.0.1:50051 your_user@your_remote_host

Query with Local ``alphagenome`` Library
----------------------------------------

Use ``DnaClient`` with an insecure channel to your local tunnel:

.. code-block:: python

   import grpc
   from alphagenome.models import dna_client

   channel = grpc.insecure_channel(
       "127.0.0.1:50051",
       options=[
           ("grpc.max_send_message_length", -1),
           ("grpc.max_receive_message_length", -1),
       ],
   )
   client = dna_client.DnaClient(channel=channel)

   sequence = "GATTACA".center(dna_client.SEQUENCE_LENGTH_16KB, "N")
   output = client.predict_sequence(
       sequence=sequence,
       organism=dna_client.Organism.HOMO_SAPIENS,
       requested_outputs=[dna_client.OutputType.DNASE],
       ontology_terms=["UBERON:0002048"],
   )

   print("DNASE values shape:", output.dnase.values.shape)
   print(output.dnase.metadata.head(3).to_string(index=False))

.. note::

   For local serving, instantiate ``dna_client.DnaClient`` directly with your
   channel, as shown above.
   ``dna_client.create(...)`` is intended for the hosted Google endpoint.

TLS
---

By default the gRPC port serves plaintext. Use plaintext only on a trusted
network or through an SSH tunnel. To serve TLS, give a PEM certificate chain
and its private key:

.. code-block:: bash

   agt serve \
     --weights /ABS/PATH/model.pth \
     --fasta /ABS/PATH/hg38.fa \
     --host 0.0.0.0 \
     --grpc-port 50051 \
     --grpc-tls-cert /ABS/PATH/server.crt \
     --grpc-tls-key /ABS/PATH/server.key

Give both flags or neither. The key must not be encrypted. Use an RSA key
or an EC key with a named curve: gRPC rejects explicit curve parameters,
which macOS ``/usr/bin/openssl`` (LibreSSL) writes unless you add
``-pkeyopt ec_param_enc:named_curve``. ``agt serve`` checks the pair, with
gRPC itself, before it loads the model. TLS applies only to the gRPC
port. The REST port stays plaintext.

The certificate must name the host that clients connect to. To connect by
IP address, the certificate needs that IP address in its subject
alternative names. For a test, you can make a self-signed certificate:

.. code-block:: bash

   openssl req -x509 -newkey rsa:2048 -nodes -days 30 \
     -keyout server.key -out server.crt -subj /CN=your_host \
     -addext "subjectAltName=DNS:your_host"

Clients that do not already trust the issuer must load the certificate:

.. code-block:: python

   import grpc
   from alphagenome.models import dna_client

   with open("server.crt", "rb") as f:
       credentials = grpc.ssl_channel_credentials(root_certificates=f.read())
   channel = grpc.secure_channel(
       "your_host:50051",
       credentials,
       options=[
           ("grpc.max_send_message_length", -1),
           ("grpc.max_receive_message_length", -1),
       ],
   )
   client = dna_client.DnaClient(channel=channel)
