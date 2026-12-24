---
titolo_ricerca: "Autoencoder: comprimere e ricostruire"
descrizione: "Che cos'è un autoencoder: la strozzatura che lo costringe a
  imparare, il legame con la PCA, un esempio in poche righe e perché da solo non
  basta."
---
# Comprimere e ricostruire, e perché non basta

Un museo conserva in magazzino più quadri di quanti ne possa appendere alle
pareti, e ha un archivista incaricato di schedarli. Per ogni quadro l’archivista
compila una scheda molto più piccola dell’originale, e la ripone in un cassetto.
Per sapere se le schede servono a qualcosa si chiama un copista, gli si
consegna una scheda e nient’altro, e si guarda se il quadro che ridipinge
somiglia a quello di partenza. Se somiglia, la scheda conteneva l’essenziale.

Archivista e copista imparano il mestiere insieme, perché una scheda è buona
soltanto rispetto a chi la deve leggere, mai in assoluto. Se il copista sa già
dipingere una cornice dorata, ad esempio, l’archivista non ha bisogno di
annotarla; se non lo sa, la scheda deve dedicarle una riga. Nessuno dei due ha
ricevuto istruzioni su che cosa sia importante in un quadro: lavorando, si sono
divisi da soli che cosa deve stare sulla scheda e che cosa il copista sa già
fare.

Il sistema formato dall’archivista e dal copista è l’autoencoder, già usato
nella {doc}`sezione sui codec neurali </Audio/codec-neurali>` per comprimere il
suono. Un autoencoder è una coppia di reti con la forma di una clessidra,
larga alle due estremità e strettissima in mezzo
({numref}`fig-autoencoder-clessidra`).
L’encoder («chi codifica») riduce il dato a un **codice** $\mathbf{z}$, detto
anche latente; il decoder («chi decodifica») ricostruisce il dato a partire dal
solo codice. Nel museo l’archivista è l’encoder, il copista è il decoder e la
scheda è il codice; la classe Python che li realizza tutti e due si chiama
`Clessidra`.

Il codice è un vettore $\mathbf{z} \in \mathbb{R}^L$, cioè un punto di uno
spazio a $L$ dimensioni che prende il nome di **spazio latente** ($L = 8$
nell’esperimento sulle cifre). In questo spazio fra due codici si può misurare
una distanza, e quindi ha senso parlare di codici vicini, del punto che sta a
metà strada fra due codici e di un cammino che porta dall’uno all’altro.

Per il suono l’autoencoder serviva a comprimere; qui ci interessa una domanda
diversa: un autoencoder capace di comprimere tutti i dati sa anche generarne di
nuovi? In generale la risposta è no, e la ragione non dipende dalla bravura
della rete. La funzione obiettivo dell’autoencoder non stabilisce in quale
regione dello spazio latente debbano cadere i codici, e per questo [niente
garantisce che un codice scelto a caso venga decodificato in un dato
plausibile]{.pt-matita}.

## La strozzatura è il compito

Qui interessa il codice che l’autoencoder produce, più del grado di
compressione che raggiunge. La parte stretta della clessidra, la
dimensione $L$ del codice, è il passaggio obbligato per tutta l’informazione che
va dall’encoder al decoder, e si chiama **strozzatura** (*bottleneck*).

`````{tab} Elementare

Archivista e copista sono le due metà di una clessidra, e la scheda è la
strozzatura in mezzo, il collo stretto da cui deve passare tutto. L’archivista
riduce il quadro a una scheda di pochi numeri, il copista prova a ricavare di
nuovo il quadro da quella scheda, e la pagella è una sola per tutti e due:
quanto la copia somiglia all’originale, un quadro alla volta.

Una scheda di due numeri si può segnare come un punto su un foglio. Una scheda
di otto numeri è ancora un punto, in uno spazio che non si può disegnare ma in
cui le distanze si misurano allo stesso modo. Le schede stanno quindi su una
mappa, alcune vicine fra loro e altre lontane.

Il museo vuole la strozzatura per una ragione precisa: se all’archivista
fosse permesso scrivere una scheda lunga quanto il quadro, la scriverebbe
identica al quadro, il copista la ricopierebbe, e i due avrebbero imparato
soltanto a fare fotocopie. [Dovendo scrivere in poche righe, l’archivista è
costretto a decidere che cosa conta]{.pt-matita}, ed è proprio questa decisione
che ci interessa.

La strozzatura è il primo modo di impedire la fotocopia, ma non l’unico. Il
museo può anche lasciare la scheda lunga, persino più del quadro, e far pagare
l’inchiostro. Poiché ogni riga scritta ha un costo, per ogni quadro l’archivista
ne riempie poche e lascia bianche le altre, e quadri diversi riempiono righe
diverse.

Quando il museo ha cominciato a far pagare l’inchiostro, l’archivista non c’era
ancora. Per ogni quadro il copista provava una scheda dopo l’altra, e teneva
quella che gli bastava a ridipingerlo usando meno inchiostro. Dopo migliaia di
pezzetti di fotografie di boschi e di prati, ogni riga della scheda finiva per
descrivere un piccolo contorno inclinato, simile a quelli a cui rispondono le
cellule della vista nel nostro cervello. Cercare la scheda quadro per quadro,
però, era lento. Per questo si è aggiunto un archivista che indovina al primo
colpo la scheda che la ricerca troverebbe, e alla fine la ricerca è sparita del
tutto: è rimasto l’archivista che scrive da solo la scheda, e che paga
l’inchiostro.

Un altro modo di impedire la fotocopia è sporcare i quadri. Il museo mette
qualche macchia su ogni quadro prima di consegnarlo all’archivista, e il copista
prende un buon voto solo se restituisce il quadro pulito: una fotocopia,
invece, ricopierebbe anche le macchie.

L’ultima regola si spiega con un ritratto. Se la testa del ritratto gira
un po’ a destra, la scheda deve registrare il cambiamento, altrimenti la copia
avrebbe la testa dritta. Se invece sulla tela compare un graffio, la scheda può
ignorarlo, perché nessun quadro del museo differisce da un altro per un
graffio. Il museo allora mette un prezzo su quanto cambia la scheda quando il
quadro cambia di poco. Una fotocopia riporta ogni ritocco così com’è, e quindi
paga quel prezzo per intero.

Questa richiesta, da sola, spingerebbe l’archivista a scrivere la stessa scheda
per tutti i quadri, perché una scheda che non cambia mai non paga nessun
prezzo. Il copista, però, deve ridipingere quadri diversi, e spinge nella
direzione opposta. Nelle prove, la scheda che risulta da queste due spinte
resta sensibile ai cambiamenti che portano da un quadro vero a un altro quadro
vero, e insensibile a quelli che nessun pittore farebbe. Questo vale se i
quadri veri differiscono fra loro per poche cose, come si suppone. Resta un
limite: il prezzo si calcola soltanto sui quadri del museo, quelli su cui si
danno i voti. Davanti a una tela diversa da tutte nessuno ha controllato la
scheda, che può cambiare quanto vuole.

La regola del prezzo ha anche una scappatoia. L’archivista può scrivere ogni
numero diviso per mille: così la scheda cambia pochissimo, qualunque cosa
succeda al quadro. Il copista, a sua volta, moltiplica per mille prima di
dipingere, e la copia esce perfetta. La richiesta del museo è soddisfatta, e
nessuno dei due ha imparato niente.

Per chiudere la scappatoia, i due devono usare la stessa tabella, quella che
dice quanto ogni punto della tela pesa su ciascuna riga della scheda. In questo
modo chi divide per mille quando scrive divide per mille anche quando dipinge.
Ad esempio, un punto che sulla tela vale 4 diventa 0,004 sulla scheda e
0,000004 sulla copia, che così non somiglia più a niente.

Le macchie e la scheda che cambia poco sono legate fra loro. Per restituire
pulito un quadro appena macchiato, il copista deve fare in modo che la copia
cambi meno di quanto è cambiato il quadro sporcato. È la stessa richiesta del
prezzo sul cambiamento, rivolta alla copia invece che alla scheda, e vale
finché le macchie restano leggere e la copia somiglia già bene al quadro.

Un copista che ripulisce bene impara anche una cosa che nessuno gli ha chiesto:
davanti a una tela qualunque, sa in quale direzione ritoccarla perché somigli di
più ai quadri del museo. Con un ritocco dopo l’altro, e un po’ di caso in mezzo,
la tela si avvicina a qualcosa che sembra un quadro. È un modo di inventare
quadri nuovi, ma lavora sempre sulle tele e mai sulle schede.

Tutte queste regole, la strozzatura, l’inchiostro, le macchie e il prezzo sul
cambiamento, hanno una cosa in comune: il museo giudica sempre una scheda alla
volta, confrontandola con il quadro da cui viene. Nessuno stende mai tutte le
schede sulla mappa per vedere come sono disposte, quali vicine e quali lontane.

Qualunque sia la regola, sulla scheda finiscono le cose che il copista non
saprebbe indovinare da solo (qual è il soggetto, com’è composto il quadro, quali
colori dominano), e non finiscono quelle che sa rimettere senza aiuto (la grana
della tela, il modo in cui uno sfondo sfuma). Il copista non ricorda questi
dettagli quadro per quadro: ne dipinge una versione media, sempre la stessa per
tutti i quadri che hanno la stessa scheda. Dalla scheda, quindi, il copista non
inventa niente; e in mano non ha mai avuto una scheda che non venisse da un
quadro vero.

`````

`````{tab} Superiore

Un autoencoder è una coppia di funzioni parametriche, l’encoder
$e_\phi: \mathbb{R}^D \to \mathbb{R}^L$ e il decoder
$d_\theta: \mathbb{R}^L \to \mathbb{R}^D$, addestrate insieme a minimizzare
l’**errore di ricostruzione**

$$
\mathcal{L}(\phi, \theta) = \frac{1}{N} \sum_{i=1}^{N}
\ell\big(\mathbf{x}_i,\; d_\theta(e_\phi(\mathbf{x}_i))\big),
$$

dove $\mathbf{x}_i$ è l’$i$-esimo esempio, $D$ la dimensione del dato, $L$
quella del codice $\mathbf{z}_i = e_\phi(\mathbf{x}_i)$, $N$ il numero di
esempi e $\ell$ una misura dello scarto fra il dato e la sua ricostruzione,
sommata sulle $D$ componenti. Come misura si usa l’errore quadratico, oppure la
cross-entropia per componente, come nell’addestramento sulle cifre scritte a
mano; ed è la somma sui pixel a fare del risultato un costo «per cifra» e non
«per pixel».

Il vincolo $L \ll D$ è la strozzatura, e [senza un vincolo il problema è
banale]{.pt-matita}. Infatti, se $L \ge D$, basta scegliere $d_\theta$ ed
$e_\phi$ l’una inversa dell’altra (ad esempio l’identità), e la loss raggiunge
il suo minimo senza che la coppia abbia imparato niente.

La strozzatura, però, non è l’unico vincolo possibile, e per questo non fa
parte della definizione: altri vincoli rendono il problema non banale senza
richiedere alcuna strozzatura. Lo *sparse autoencoder* chiede che in ogni
codice si attivino pochissime componenti, e può averne anche più di quante ne
abbia il dato di partenza; ritorna nel capitolo sull’{doc}`interpretabilità
</Interpretabilita/attribuzione-e-meccanicistica>`. Il *denoising autoencoder*
ricostruisce il dato a partire da una sua copia sporcata di rumore, e il
capitolo sui {doc}`modelli a energia
</ModelliEnergia/oltre-la-partizione>` lo riprende più avanti.
L’**autoencoder contrattivo**, infine, pretende che il codice cambi poco quando
il dato cambia poco.

Scritti come funzioni obiettivo, questi vincoli sono tre modifiche di
$\mathcal{L}$. La sparsità aggiunge un termine $\lambda \sum_j \lvert z_{ij}
\rvert$, e ammette $L$ anche maggiore di $D$. Il denoising sostituisce
$\ell(\mathbf{x}_i, d_\theta(e_\phi(\mathbf{x}_i)))$ con
$\mathbb{E}_{\tilde{\mathbf{x}} \sim C(\tilde{\mathbf{x}} \mid \mathbf{x}_i)}\,
\ell(\mathbf{x}_i, d_\theta(e_\phi(\tilde{\mathbf{x}})))$, dove $C$ è il
processo che sporca il dato (rumore gaussiano, pixel azzerati)
{cite}`vincent2008extracting`. Il contrattivo di Rifai e colleghi
{cite}`rifai2011contractive` aggiunge il quadrato della norma di Frobenius
dello jacobiano dell’encoder, $\lambda\,\lVert \partial e_\phi(\mathbf{x}_i) /
\partial \mathbf{x}_i \rVert_F^2$. In tutti e tre i casi l’identità smette di
essere una soluzione: la sparsità e la contrazione la penalizzano, e con il
rumore l'identità restituirebbe l'ingresso sporco. Per la sparsità occorre
anche un limite alla scala del decoder (se è lineare, alla norma delle sue
colonne): altrimenti basta rimpicciolire il codice e ingrandire il decoder, e
la penalità cala quanto si vuole senza che niente si spenga.

La versione sparsa ha un antenato privo di encoder, la **codifica sparsa** di
Olshausen e Field {cite}`olshausen1996emergence`. Il modello è formato da un
decoder lineare $\mathbf{B} \in \mathbb{R}^{D \times L}$, detto **dizionario**,
che può essere anche sovracompleto; il codice di ciascun dato è

$$
\mathbf{z}^\star(\mathbf{x}) = \arg\min_{\mathbf{z}}\;
\tfrac12\,\lVert \mathbf{x} - \mathbf{B}\mathbf{z} \rVert_2^2
+ \lambda \sum_{j=1}^{L} S(z_j),
$$

dove $S$ è una penalità di sparsità. Olshausen e Field ne provano diverse, fra
cui $\log(1 + z^2)$ e $\lvert z \rvert$, e ottengono risultati qualitativamente
simili. Con $S(z) = \lvert z \rvert$ il problema in $\mathbf{z}$ è convesso e
coincide con il *basis pursuit denoising* di Chen, Donoho e Saunders
{cite}`chen1998atomic`, che è la forma di uso più comune. Il problema congiunto
in $\mathbf{z}$ e $\mathbf{B}$, invece, non è convesso, e lo si affronta come
in k-means, alternando la ricerca dei codici a dizionario fisso e
l’aggiornamento del dizionario a codici fissi.

Addestrato su piccoli ritagli di immagini naturali, il dizionario si riempie di
rilevatori di bordi localizzati e orientati, simili ai campi recettivi delle
cellule semplici della corteccia visiva primaria. L’inferenza, d’altra parte, è
costosa, perché ogni codice è il risultato di un’ottimizzazione.

La *decomposizione sparsa predittiva* (PSD) di Kavukcuoglu, Ranzato e LeCun
{cite}`kavukcuoglu2008fast` aggiunge un encoder
$e_\phi(\mathbf{x}) = \mathbf{G}\tanh(\mathbf{W}\mathbf{x} + \mathbf{c})$, con
$\mathbf{W} \in \mathbb{R}^{L \times D}$, $\mathbf{c} \in \mathbb{R}^{L}$ e
$\mathbf{G}$ diagonale. Nella stessa funzione obiettivo compare un termine
$\alpha\,\lVert \mathbf{z} - e_\phi(\mathbf{x}) \rVert_2^2$, il cui peso
$\alpha$ stabilisce quanto il codice deve restare vicino alla predizione
dell’encoder. L’addestramento alterna la minimizzazione in $\mathbf{z}$, a
partire da $e_\phi(\mathbf{x})$, e un passo di gradiente su $\mathbf{B}$ e su
$\phi$; a regime il codice si ottiene con una passata in avanti. Con
$\alpha = 0$ si torna alla codifica sparsa. Lo sparse autoencoder è il passo
successivo: per produrre il codice tiene soltanto l’encoder (il decoder resta e
fa da dizionario), e applica la penalità direttamente all’uscita dell’encoder.

Un argomento, sostenuto più dagli esperimenti che da un teorema, spiega che cosa
impari l’autoencoder contrattivo. Con la sola penalità l’ottimo sarebbe un
encoder costante; con la sola ricostruzione, e $L \ge D$, sarebbe l’identità.
Il compromesso fra i due termini è un encoder che, vicino agli esempi di
addestramento, contrae in quasi tutte le direzioni e resta sensibile soltanto
lungo poche, diverse da punto a punto.

Se i dati si concentrano vicino a una varietà di dimensione bassa (è l’*ipotesi
della varietà*, che qui si assume), queste poche direzioni sono le direzioni
tangenti alla varietà: lungo di esse, infatti, si trovano gli esempi vicini che
la ricostruzione deve tenere distinti. Le direzioni si leggono nei vettori
singolari destri associati ai pochi valori singolari grandi dello jacobiano
{cite}`rifai2011contractive,goodfellow2016deep`. Si noti che lontano dai dati la
penalità non viene mai calcolata, e lì l’encoder può anche dilatare.

Per un encoder di un solo strato con sigmoide,
$\mathbf{z} = \sigma(\mathbf{W}\mathbf{x} + \mathbf{b})$ (qui $\sigma$ è la
sigmoide, non una deviazione standard), lo jacobiano è
$\operatorname{diag}\big(z_j(1-z_j)\big)\,\mathbf{W}$ e la penalità ha la forma
chiusa $\sum_{j=1}^{L} \big(z_j(1-z_j)\big)^2 \sum_{k=1}^{D} W_{jk}^2$, dove
$j$ scorre le componenti del codice e $k$ quelle del dato. La penalità si
calcola in $O(DL)$, come l’errore di ricostruzione, e mostra le due vie con cui
l’encoder può contrarre: pesi piccoli oppure unità sature, nelle quali
$z_j(1-z_j)$ si annulla. Con un encoder lineare la prima via è la sola, e la
penalità si riduce al weight decay $\lVert\mathbf{W}\rVert_F^2$.

Con un encoder più profondo la forma chiusa non esiste, e per ottenere lo
jacobiano esatto servono $L$ passate all’indietro per ogni esempio. Rifai e
colleghi evitano questo calcolo impilando encoder di uno strato, addestrati uno
alla volta, ciascuno con la propria forma chiusa.

Occorre però vincolare la scala del decoder. Un encoder che moltiplica per una
costante piccola $a$, seguito da un decoder che divide per $a$, rende infatti la
penalità piccola a piacere senza aver imparato niente. I pesi legati,
$\mathbf{W}$ nell’encoder e $\mathbf{W}^\top$ nel decoder, impediscono questa
scappatoia.

Il contrattivo è strettamente legato al denoising. Con rumore gaussiano di
deviazione standard $s$ piccola, errore quadratico e una ricostruzione che resta
vicina all’identità, $d_\theta(e_\phi(\mathbf{x})) = \mathbf{x} + o(1)$
per $s \to 0$, la loss del denoising è pari all’errore di ricostruzione più
$s^2$ volte la stessa penalità contrattiva. La penalità, però, è calcolata sullo
jacobiano dell’intera ricostruzione $d_\theta \circ e_\phi$, invece che su
quello del solo encoder. Se la ricostruzione non resta vicina all’identità,
nello sviluppo rimane un termine dello stesso ordine $s^2$, proporzionale allo
scarto di ricostruzione e alle derivate seconde di $d_\theta \circ e_\phi$.

Per un autoencoder di capacità illimitata, poi, la ricostruzione ottima sposta
ogni punto in cui la densità è positiva di
$s^2\,\nabla_{\mathbf{x}} \log p(\mathbf{x})$, cioè lungo lo *score*, il
gradiente del logaritmo della densità. È lo stesso oggetto che il denoising
score matching, trattato nel capitolo sui {doc}`modelli a energia
</ModelliEnergia/oltre-la-partizione>`, stima per costruzione, e che Vincent
aveva già trovato per un denoising di forma particolare
{cite}`vincent2011connection`. Tutte e due le affermazioni, quella sulla
penalità e quella sullo score, valgono a meno di termini $o(s^2)$
{cite}`alain2014regularized`.

Lo score basta a generare, ma senza estrarre alcun codice: nello stesso
lavoro, Alain e Bengio generano camminando nello spazio dei dati con una catena
di Markov guidata da $d_\theta(e_\phi(\mathbf{x})) - \mathbf{x}$, che
costruiscono con Metropolis-Hastings.

Nella definizione di $\mathcal{L}$, tuttavia, non compare alcuna
distribuzione. La densità $p(\mathbf{x})$ dello score si ricava dall’ottimo, ma
non è scritta nella loss; e manca una $p(\mathbf{z})$, quindi non esiste niente
da cui estrarre un codice. Nella loss ci sono soltanto una funzione che
comprime, una che decomprime e uno scarto da minimizzare.

La loss, poi, vincola i codici soltanto uno per uno, ciascuno attraverso la
propria ricostruzione, e non dice nulla su come i codici siano disposti fra
loro. Inoltre il decoder non inventa i dettagli che il codice non determina:
con l’errore quadratico, come con la cross-entropia per componente, il decoder
ottimo a encoder fissato restituisce la {doc}`media condizionata
</RetiNeurali/da-dove-viene-la-loss>` $\mathbb{E}[\mathbf{x} \mid \mathbf{z}]$,
che è la stessa per tutti i dati che hanno quel codice. Queste due proprietà non
sono dimenticanze da correggere in un secondo momento: fanno parte della
definizione, e da esse discendono i difetti che le prove sulle cifre mettono in
luce.

`````

## L’autoencoder lineare è la PCA

Se encoder e decoder sono funzioni lineari, più un termine costante,
l’autoencoder ritrova la PCA (*principal component analysis*), l’analisi
delle componenti principali della {doc}`sezione su riduzione e clustering
</MachineLearning/riduzione-clustering>`, che individua le $L$ direzioni lungo
le quali i dati variano di più. Alla stessa famiglia di modelli lineari
appartiene l’analisi fattoriale di Spearman, che fa un’ipotesi diversa sul
rumore.

`````{tab} Elementare

Supponiamo che ai due sia vietato essere creativi. Ogni numero della scheda
deve essere una miscela fissa dei punti della tela, «tanto di questo più tanto
di quello»: ad esempio tre volte il primo punto, meno il secondo, più metà del
terzo, e così via. La miscela è la stessa per tutti i quadri, e a sua volta ogni
quadro ridipinto deve essere una miscela fissa dei numeri della scheda.

In queste condizioni non resta niente da inventare, e la soluzione migliore è
già nota: disporre i quadri su una mappa piatta, tesa lungo le poche direzioni
in cui i quadri differiscono di più. È l’analisi delle componenti principali
della sezione su riduzione e clustering. Su quella mappa, poi, i due possono
tracciare gli assi come preferiscono, dritti, ruotati o anche inclinati fra
loro: la mappa resta la stessa, e restano uguali anche le copie.

A questa soluzione i due arrivano anche procedendo a tentoni, correggendo
le miscele un poco alla volta. Per qualunque altra sistemazione esiste sempre
un ritocco che migliora le copie, e quindi lungo la strada non c’è un punto
morto in cui fermarsi prima del tempo.

Dei due divieti, però, è il secondo a decidere il risultato. Se il copista deve
comunque usare una miscela fissa, i quadri che ridipinge cadono in ogni caso
sulla mappa piatta, e all’archivista si può concedere qualunque libertà senza
che cambi niente.

A tutti e due serve un solo permesso: partire dal quadro medio del museo e
annotare soltanto di quanto il quadro che hanno davanti se ne discosta. Senza
questo permesso la mappa è costretta a passare per il quadro fatto di niente,
la tela bianca, e una mappa così quasi mai è quella giusta.

Liberi da quei divieti, archivista e copista sono quindi [la stessa coppia di
prima, con un permesso in più: quello di incurvare la mappa]{.pt-matita}, e a
incurvarla è il copista. Il nuovo permesso, però, toglie la garanzia di prima:
su una mappa curva i ritocchi possono fermarsi in una sistemazione che non è la
migliore. La differenza fra le due versioni dice anche quando conviene l’una e
quando l’altra. Se i quadri stanno davvero su una mappa piatta, incurvarla non
serve; se stanno su una superficie piegata, una mappa piatta può soltanto
approssimarla.

`````

`````{tab} Superiore

Siano $e_\phi$ e $d_\theta$ affini e $\ell$ l’errore quadratico. Il minimo della
loss si raggiunge quando la ricostruzione $d_\theta(e_\phi(\mathbf{x}))$ è la
proiezione ortogonale di $\mathbf{x}$ sul sottospazio affine che passa per la
media dei dati ed è generato dalle prime $L$ componenti principali dei dati
centrati {cite}`bourlard1988auto,baldi1989neural`; il codice è un sistema di
coordinate su questo sottospazio.

Baldi e Hornik dimostrano anche un risultato utile per l’addestramento: se la
covarianza dei dati ha rango pieno e autovalori distinti, quel minimo globale è
l’unico minimo locale, e ogni altro punto critico (le proiezioni su sottospazi
generati da altri autovettori, di dimensione al più $L$) è un punto di sella.
Nel caso lineare, quindi, la discesa del gradiente non ha minimi locali in cui
restare intrappolata; con una non linearità nel decoder, tuttavia, questa
garanzia viene meno.

Anche la centratura ha un ruolo. Con mappe puramente lineari e dati non
centrati, il minimo è il sottospazio dei primi $L$ vettori singolari destri
della matrice grezza, come stabilisce il teorema di Eckart e Young
{cite}`eckart1936approximation` sulla migliore approssimazione di rango $L$ in
norma di Frobenius. Il sottospazio così
ottenuto passa per l’origine, e in generale non coincide con quello della PCA.
Della centratura si occupa il termine additivo, ed è per questo che le
`nn.Linear` della `Clessidra` lo hanno.

Si noti inoltre che la soluzione è unica soltanto a meno di un cambio di base
nel latente. L’autoencoder lineare recupera cioè il *sottospazio* di massima
varianza, ma non le singole direzioni principali né il loro ordinamento. Per
ritrovare le direzioni servono due vincoli in più, l'ortonormalità delle
direzioni e il loro ordinamento per varianza decrescente: la PCA li impone,
l’autoencoder no.

La PCA si collega al modello lineare-gaussiano dell’apertura del capitolo,
nella versione a rumore isotropo. La soluzione a massima verosimiglianza della
PCA probabilistica individua il sottospazio principale per qualunque varianza
del rumore, e nel limite di rumore infinitesimo la ricostruzione si riduce alla
proiezione ortogonale, cioè alla PCA. L’analisi fattoriale di Spearman
appartiene invece alla stessa famiglia, ma con una varianza di rumore propria
per ciascuna componente osservata, e in questo caso una soluzione in forma
chiusa non esiste.

Il vincolo di affinità è asimmetrico, e dipende da dove si collocano le non
linearità. Bourlard e Kamp dimostrano la parte negativa del risultato, che è
anche la più sorprendente: in una rete a tre strati con uscita lineare, una non
linearità nello strato nascosto non serve a niente, cioè l’errore non scende
sotto l’ottimo lineare.

La ragione è che le ricostruzioni appartengono all’immagine del decoder, e un
decoder affine ha per immagine un sottospazio affine, comunque sia fatto
l’encoder. Quindi [a piegare la superficie è il decoder]{.pt-matita}, mentre la
non linearità dell’encoder serve a collocare meglio ciascun dato sulla
superficie. La `Clessidra` addestrata sulle cifre scritte a mano ha una non
linearità in entrambe le parti, e per il resto (la strozzatura, una loss di sola
ricostruzione, l’assenza di probabilità) non cambia niente.

`````

Se il decoder contiene una {doc}`funzione di attivazione
</RetiNeurali/funzioni-attivazione>` non lineare, le ricostruzioni
$d_\theta(\mathbf{z})$ formano una superficie curva di dimensione $L$, invece di
un sottospazio piatto. Quella dentro l’encoder, a sua volta, serve a scegliere,
per ogni dato, un buon punto su quella superficie. Proviamo ora un autoencoder
di questo tipo su dati veri.

## Trenta righe, e funziona

Il dataset delle cifre scritte a mano di `scikit-learn` contiene 1797 immagini
di 8 pixel per lato, cioè di 64 numeri ciascuna. Comprimiamo ogni immagine in
otto numeri, un ottavo del dato, e chiediamo alla rete di ricostruirla.

Come scarto $\ell$ usiamo la cross-entropia binaria della {doc}`sezione sulla
teoria dell’informazione </Matematica/teoria-informazione>`, sommata sui
$D = 64$ pixel:

$$
\ell(\mathbf{x}, \hat{\mathbf{x}}) = -\sum_{k=1}^{D}
\big[\, x_k \log \hat{x}_k + (1 - x_k) \log (1 - \hat{x}_k) \,\big],
$$

dove $x_k \in [0, 1]$ è il grigio del pixel $k$ e $\hat{x}_k$ la probabilità di
«scuro» che il decoder gli assegna. Questa misura non conta di quanti livelli
di grigio la copia differisce dall’originale: valuta, pixel per pixel, quanto il
decoder si è sbilanciato e quanto la sua previsione era giusta, e restituisce un
numero espresso in unità di informazione.

Una riga del codice, `torch.set_num_threads(1)`, non riguarda gli autoencoder:
chiede a PyTorch di eseguire i calcoli su un solo nucleo del processore, in modo
che i numeri stampati non dipendano da quanti nuclei ha la macchina.[^thread]

```python
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits

torch.manual_seed(0)
# un thread solo: cosi' i numeri stampati qui sotto non dipendono da quanti
# nuclei ha la macchina, e su dati piccoli come questi e' anche piu' veloce.
# Su un altro processore, pero', qualche cifra puo' cambiare
torch.set_num_threads(1)

# 1797 cifre scritte a mano, 8x8 pixel, riportate fra 0 (chiaro) e 1 (scuro)
X = torch.tensor(load_digits().data / 16.0, dtype=torch.float32)


class Clessidra(nn.Module):
    """Encoder e decoder, con la strozzatura in mezzo."""

    def __init__(self, latente=8):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(64, 48), nn.ReLU(),
                                     nn.Linear(48, latente))
        self.decoder = nn.Sequential(nn.Linear(latente, 48), nn.ReLU(),
                                     nn.Linear(48, 64))


rete = Clessidra()
opt = torch.optim.Adam(rete.parameters(), lr=3e-3)
for passo in range(4000):
    # il decoder esce in logit; la cross-entropia li confronta col grigio vero
    perdita = F.binary_cross_entropy_with_logits(
        rete.decoder(rete.encoder(X)), X, reduction="sum") / len(X)
    opt.zero_grad()
    perdita.backward()
    opt.step()

print(f"errore di ricostruzione:   {perdita.item():.1f} nat per cifra")

# il metro di paragone: chi non guarda la cifra e dichiara, per ogni pixel,
# il grigio medio che quel pixel ha su tutte le 1797 cifre
marginale = F.binary_cross_entropy(
    X.mean(0).expand_as(X), X, reduction="sum") / len(X)
print(f"chi non guarda la cifra:  {marginale.item():.1f} nat per cifra")
```

```text
errore di ricostruzione:   16.3 nat per cifra
chi non guarda la cifra:  27.1 nat per cifra
```

L’errore si misura in **nat**, un’unità strettamente imparentata con i bit dei
{doc}`richiami di matematica </Matematica/teoria-informazione>`. Il bit conta le
scelte fra due alternative; il nat fa lo stesso calcolo con il numero 2,718…
(il numero $e$ dei matematici) al posto del 2, e un nat vale circa 1,44 bit.
L’errore è il numero medio di nat che servono a chi deve indovinare la cifra un
pixel alla volta: più è alto, peggiori sono state le previsioni.

La misura va letta con due riserve. La prima è che la formula è pensata per
pixel tutti bianchi o tutti neri, e sui grigi intermedi non corrisponde più a
una probabilità vera: i suoi nat servono come metro per confrontare due
modelli, non come misura assoluta. La seconda è che le cifre su cui si misura
l’errore sono le stesse su cui la rete si è addestrata: il confronto dice
quanto bene i due modelli prevedono queste cifre, non quanto bene si
comporterebbero su cifre mai viste.

Il valore 16,3, da solo, non direbbe niente, e per valutarlo serve un termine di
paragone. Confrontarsi con chi tira a caso sarebbe troppo facile; il confronto
giusto è con chi ha esaminato attentamente tutte le cifre ma non
guarda quella che deve ricostruire, e per ogni pixel dichiara soltanto il
grigio che quel pixel ha in media. Questo modello ha un errore di 27,1 nat,
mentre l’autoencoder, che dispone di otto numeri, ne ha 16,3, cioè tre quinti
del primo, pur avendo compresso la cifra in un ottavo dello spazio. Il valore
27,1 tornerà nella {doc}`sezione sul latente che si usa
</ModelliLatenti/il-latente-che-si-usa>`, dove sarà il segno di un collasso.

```python
LIVELLI = " .:-=+*#%"


def affianca(*immagini):
    """Le immagini 8x8 stampate una accanto all'altra, in caratteri."""
    griglie = [(im.reshape(8, 8) * 8).round().long().clamp(0, 8) for im in immagini]
    return "\n".join("   ".join("".join(LIVELLI[i] for i in g[r]) for g in griglie)
                     for r in range(8))


with torch.no_grad():
    codici = rete.encoder(X)
    ricostruite = torch.sigmoid(rete.decoder(codici))

print("quattro cifre vere")
print(affianca(*X[:4]))
print("\nle stesse, rifatte a partire da otto numeri")
print(affianca(*ricostruite[:4]))
```

```text
quattro cifre vere
  :*=         **:        :%*       =%*
  *%+%:       *%=       :%%#      =*-%:
 :%. *=      :%%-       =*=%      . **
 :*  ==     =%%%.        -%*       .%*
 :=  ==       %%:       =*%          **
 :*  *=       %%-      =%%:           +=
 .#:+*        %%-      :*%%*:      =::#=
  -*+         *%+        :*%=      =**=

le stesse, rifatte a partire da otto numeri
  -#*:        =#:        -%*       -#+
  #*+#.      .%%=       .###.     :*+#:
 :#..#-      =%%-       :**#      .:+%.
 :+  ++     .*%%.       .=#=       .*#.
 :=  ==      :%%.       +%#          +*
 .*  *:      .#%-      =%%*.          *-
  *=*#       .#%-      :###*.      ::-#=
  -#*.        +#=        :#%+      =##+
```

Le quattro cifre vere sono uno zero, un uno, un due e un tre. Le prime due si
leggono a colpo d’occhio; il due si riconosce dalla base larga nella penultima
riga; il tre, invece, si legge solo sapendo già che cifra è. Le cifre
ricostruite riproducono quelle vere tratto per tratto, pur partendo da soli
otto numeri: [la compressione funziona e non è in discussione]{.pt-matita}.

## Il cammino che si perde

Prendiamo due cifre vere e i loro codici, $\mathbf{z}_0$ e $\mathbf{z}_1$, e
camminiamo in linea retta dall’uno all’altro, facendo decodificare ogni tappa
del cammino. In formula, le tappe sono i codici
$\mathbf{z}_t = (1 - t)\,\mathbf{z}_0 + t\,\mathbf{z}_1$, con $t$ che va da 0 a
1, e il calcolo si fa separatamente su ciascuna delle otto posizioni del
codice. Ad esempio, se il primo codice comincia con 3 e il secondo con 7, quel
numero vale 4 a un quarto del cammino e 5 a metà strada. Se lo spazio latente
fosse ben organizzato, dovremmo vedere una cifra trasformarsi con continuità
nell’altra.

Per sapere se le tappe cadono in zone del latente che il decoder ha già
incontrato serve anche una distanza fra codici. Usiamo quella euclidea,
$\lVert \mathbf{z} - \mathbf{z}'
\rVert = \sqrt{\textstyle\sum_j (z_j - z'_j)^2}$,
che è il teorema di Pitagora con otto cateti invece di due. Fra i codici
$(3, 1)$ e $(7, 4)$, per esempio, la distanza è $\sqrt{4^2 + 3^2} = 5$. Come
metro di paragone usiamo la **spaziatura** tipica, la distanza mediana fra
un codice vero e il codice vero più vicino.

```python
with torch.no_grad():
    partenza, arrivo = codici[0], codici[1]      # lo zero e l'uno di prima
    tappe = torch.stack([partenza + t * (arrivo - partenza)
                         for t in torch.linspace(0, 1, 5)])
    print(affianca(*torch.sigmoid(rete.decoder(tappe))))

# quanto dista ogni tappa dal codice vero piu' vicino, e quanto distano di
# solito due codici veri vicini
fra_codici = torch.cdist(codici, codici)
fra_codici.fill_diagonal_(float("inf"))
spaziatura = fra_codici.min(1).values.median()
dalle_tappe = torch.cdist(tappe, codici).min(1).values
print("\ndal codice vero piu' vicino: "
      + "  ".join(f"{d:.2f}" for d in dalle_tappe))
print(f"spaziatura tipica:           {spaziatura:.2f}")
```

```text
  -#*:       .++.       .=*:       .+*.        =#:
  #*+#.      **+#.      +*+*       -%#=       .%%=
 :#..#-     .#..#:      *-:*.      *#++       =%%-
 :+  ++     .*:.+.     .***+      .*##=      .*%%.
 :=  ==     .*:.=.      *##=       -#%:       :%%.
 .*  *:     .#..*.      *-=+       :*#=       .#%-
  *=*#       +==*       -===       :#*=       .#%-
  -#*.       .**.       .+*:        +#-        +#=

dal codice vero piu' vicino: 0.00  2.31  3.32  3.56  0.00
spaziatura tipica:           2.34
```

Agli estremi del cammino si riconoscono lo zero e l’uno. Nelle tappe
intermedie l’anello dello zero si stringe e si riempie a poco a poco di grigio,
senza mai chiudersi del tutto, poi si deforma, e infine lascia il posto a una
barra spessa che non è ancora un uno. La prima delle tre tappe intermedie è
ancora uno zero, anche se si sta sfaldando; le altre due non corrispondono a
nessuna cifra.

Le distanze dicono dove si trovano queste tappe. La prima tappa intermedia
dista dal codice vero più vicino quanto due codici veri vicini distano fra loro
(2,31 contro 2,34). La seconda e la terza distano circa una volta e mezza la
spaziatura: cadono in un tratto in cui il decoder non ha mai ricevuto un
codice, e lì risponde come può.

Lo stesso accade, e in misura maggiore, quando si prova a inventare cifre da
zero. Qui «inventare» ha un significato preciso. Si guarda dove stanno i codici
veri (il loro centro, e quanto sono sparpagliati attorno a quel centro, una
posizione alla volta); si estrae un punto a caso in quella zona, da
una gaussiana con quella media e quelle deviazioni standard; infine lo si fa
decodificare.

È il tentativo più ragionevole, ma considerare una posizione alla volta è una
semplificazione, e per questo proviamo anche a considerarle tutte insieme.

```python
with torch.no_grad():
    sorteggiati = codici.mean(0) + codici.std(0) * torch.randn(500, 8)
    inventate = torch.sigmoid(rete.decoder(sorteggiati))

print("quattro cifre decodificate da codici sorteggiati")
print(affianca(*inventate[:4]))

lontananza = torch.cdist(sorteggiati, codici).min(1).values.median()

print(f"\nfra un codice vero e il suo vicino:   {spaziatura:.2f}")
print(f"fra un codice sorteggiato e i veri:   {lontananza:.2f}"
      f"   ({lontananza / spaziatura:.1f} volte la spaziatura)")

# la stessa pesca guardando anche come le otto posizioni vanno d'accordo
# fra loro, invece di una per volta
with torch.no_grad():
    scala = torch.linalg.cholesky(torch.cov(codici.T))
    accoppiati = codici.mean(0) + torch.randn(500, 8) @ scala.T
accoppiata = torch.cdist(accoppiati, codici).min(1).values.median()

print(f"lo stesso, guardandole insieme:       {accoppiata:.2f}"
      f"   ({accoppiata / spaziatura:.1f} volte la spaziatura)")
```

```text
quattro cifre decodificate da codici sorteggiati
  =%%.       .=%%%+     .*%*       :#*
 +%%%%       *+.%%.     *%#%.     .#+*-
 #%.+#      .#  =+      #==#.     .: ++
 -+  .:     .-          ++#+         #-
 -*  ++     :=.:.       =%%-        :#:
 #%%.*%     :#-+=       #%#*        **:.
 +%%+#%      +-=:       =#*+       .#+=:
  =%%%:      .#*:       .*#=       :*+.

fra un codice vero e il suo vicino:   2.34
fra un codice sorteggiato e i veri:   5.20   (2.2 volte la spaziatura)
lo stesso, guardandole insieme:       4.21   (1.8 volte la spaziatura)
```

Le quattro immagini somigliano a cifre, ma non lo sono: la seconda e la quarta
hanno tratti che si interrompono a metà, la prima è un anello troppo spesso, la
terza è una forma piena, e nessuna delle quattro corrisponde a una cifra
precisa. Più delle immagini conta però il numero, che mostra la causa e non
soltanto il sintomo. Un codice vero dista di solito poco più di due unità dal
suo vicino più prossimo, mentre un codice campionato dista più di cinque dal
codice vero più vicino. [Campionando in quello spazio si finisce, nella maggior
parte dei casi, a più del doppio della distanza che separa due codici veri
vicini]{.pt-matita}, in una regione che il decoder non ha mai visto.

Il risultato non dipende dalla semplicità del campionamento. Con una gaussiana a
covarianza piena, che tiene conto anche di come le otto posizioni variano
insieme, il divario scende da 2,2 spaziature a 1,8, ma non sparisce: i codici
veri non sono distribuiti in una nuvola a forma di campana, nemmeno inclinata.

## Perché la strozzatura non basta

La funzione obiettivo dell’autoencoder contiene soltanto la ricostruzione, e
niente in $\mathcal{L}$ stabilisce come debbano essere disposti i codici l’uno
rispetto all’altro. [Il difetto sta quindi nella funzione obiettivo, e una rete
più grande non lo ripara]{.pt-matita}.

`````{tab} Elementare

Che cosa è stato chiesto ai due, in tutto? Una cosa sola, ripetuta milioni di
volte: «la copia somiglia all’originale?». Su quella pagella non compare da
nessuna parte la richiesta di tenere in ordine le schede sulla mappa, né
quella di riempire i vuoti fra una scheda e l’altra, né quella di dipingere
qualcosa di sensato a partire da una scheda che nessuno ha mai scritto. Poiché
nessuno l’ha chiesto, i due non l’hanno imparato.

C’è anche un motivo, non dimostrato ma plausibile, per aspettarsi di peggio. Se
l’unica cosa che conta è che ogni quadro torni indietro riconoscibile,
all’archivista conviene tenere lontani fra loro i gruppi di schede: più i
gruppi sono distanti, meno rischia che il copista li confonda.

Allontanando i gruppi, a parità di schede, si allargano i vuoti fra un gruppo e
l’altro. La mappa si ritrova così con le schede ammassate in qualche angolo,
larghe distese vuote in mezzo, e nessun confine che indichi dove finisce la
zona buona. Una mappa così va benissimo per rileggere le schede che vi sono
segnate, ma non per pescarne una nuova: non si sa dove pescare, e quasi ovunque
si peschi non c’è niente.

Manca quindi una regola su dove vanno messe le schede, e la regola è fatta di
due cose: una zona della mappa decisa in anticipo, insieme a quanto fitte vi
devono stare le schede in ogni punto, così si sa dove pescare; e un voto che
spinga le schede a disporsi proprio così, accanto al voto sulla somiglianza.
Non serve una scheda scritta meglio, ma una regola che riguardi tutte le schede
insieme.

`````

`````{tab} Superiore

L’autoencoder ottimizza soltanto la ricostruzione, e nella sua loss non compare
nulla che riguardi la distribuzione dei codici che produce. Questa
distribuzione, detta **aggregato**, è

$$
q_\phi(\mathbf{z}) = \mathbb{E}_{\mathbf{x} \sim p_{\text{dati}}}
\big[\delta\big(\mathbf{z} - e_\phi(\mathbf{x})\big)\big],
$$

dove $\delta$ è la delta di Dirac (qui l’encoder è deterministico, quindi ogni
dato contribuisce con un solo punto) e $p_{\text{dati}}$ è la distribuzione dei
dati (in pratica quella empirica, che assegna peso $1/N$ a ciascun esempio di
addestramento). L’aggregato è una misura concentrata sugli $N$ codici di quegli
esempi. Campionarla è possibile, ma equivale a codificare un esempio scelto a
caso, e restituisce quindi soltanto un codice già visto. Niente vincola il modo
in cui i codici si dispongono, e fra un codice e l'altro la misura è nulla: per
questo da essa non si ottengono codici nuovi. Per generare serve invece una
distribuzione da cui estrarre un $\mathbf{z}$ mai visto, che il decoder poi
trasforma in un dato.

Nella sezione sull’ELBO lo stesso simbolo $q_\phi(\mathbf{z})$ tornerà con
l’encoder diventato stocastico: le delta diventeranno gaussiane, e l’aggregato,
che sarà una loro mistura, prenderà il nome con cui lo chiama la letteratura,
*posterior aggregata*.

La scorciatoia ovvia è sostituire l’aggregato, a posteriori, con una gaussiana
adattata ai codici, e i rapporti misurati mostrano il risultato: $2{,}2$
spaziature con covarianza diagonale e $1{,}8$ con covarianza piena. La
gaussiana, infatti, copre una regione che $q_\phi(\mathbf{z})$ non occupa.

Niente, poi, si oppone alla dilatazione del latente. L’argomento è euristico: a
parità di ogni altra condizione, i dati si ricostruiscono meglio quando i loro
codici sono più distanti fra loro, perché il decoder ha meno occasioni di
confonderli, e nella loss non compare alcun termine che penalizzi quella
distanza.

I rapporti misurati, però, non possono rilevare questa dilatazione. Sono infatti
rapporti fra due lunghezze del latente, e moltiplicando tutti i codici per una
costante si moltiplicano tutte e due: misurano il disaccordo di forma, non la
scala. In breve si dice che il latente non è regolarizzato, e la
regolarizzazione che manca riguarda la distribuzione dei codici, non i pesi.

Servono quindi due cose insieme: una distribuzione bersaglio
$p(\mathbf{z})$ scelta in anticipo, così si sa dove campionare, e un termine
nella loss che spinga la distribuzione dei codici verso di essa.
Il fatto sorprendente è che quel termine non va inventato: scaturisce in modo
naturale da un tentativo del tutto diverso, quello di massimizzare la
verosimiglianza dei dati.

`````

L’autoencoder resta comunque il modo giusto di comprimere, ed è in questo ruolo
che compare altrove: nella {doc}`sezione sui codec
neurali </Audio/codec-neurali>` per costruire un alfabeto del suono, e nella
{doc}`sezione su Stable Diffusion </ModelliDiffusione/stable-diffusion>` per
ridurre un’immagine di quarantotto volte. In tutti e due i casi l’autoencoder ha
un elemento in più, diverso dall’uno all’altro. Per l’immagine è il termine
che la {doc}`sezione sull’ELBO </ModelliLatenti/il-salto-probabilistico>`
ricava, usato con un peso piccolissimo; per il suono è il latente fatto di
simboli della sezione sul {doc}`latente che si usa
</ModelliLatenti/il-latente-che-si-usa>`.

Anche lì, però, il compito affidato all’autoencoder resta la compressione. Il
difetto misurato qui riguarda un compito diverso, produrre dati nuovi a partire
da un codice campionato: nessuno lo ha mai chiesto a un compressore, e nessun
addestramento, per quanto lungo, glielo insegna.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un autoencoder è un archivista e un copista che si allenano insieme:
  l’archivista riduce ogni dato a una scheda di pochi numeri, il copista
  ricostruisce il dato dalla sola scheda, e il voto è uno solo, e misura
  quanto la copia somiglia all’originale.
- La strozzatura è la richiesta stessa, non un limite: se potessero scrivere una
  scheda lunga quanto il quadro, i due imparerebbero a fare fotocopie. Altre
  regole ottengono lo stesso effetto senza strozzatura: l’inchiostro a
  pagamento, i quadri sporcati da ripulire, una scheda che cambia poco quando il
  quadro cambia poco.
- La compressione funziona: otto numeri bastano a ricostruire una cifra scritta
  a mano in modo che resti riconoscibile.
- La generazione a partire da una scheda, invece, non funziona. Camminando in
  linea retta fra due schede vere si incontrano punti senza significato, e
  pescando una scheda a caso si finisce, di norma, a più del doppio della
  distanza che separa due schede vere vicine.
- La colpa non è dell’archivista: nella sua pagella l’ordine delle schede
  sulla mappa non compariva. Manca una regola su dove vanno messe le schede,
  fatta di due parti: una zona della mappa decisa in anticipo, con quanto fitte
  vi devono stare le schede, e un voto che spinga le schede a disporsi proprio
  così. La sezione sull’ELBO ricava il voto senza bisogno di inventarlo.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un autoencoder addestra $e_\phi$ e $d_\theta$ sulla sola ricostruzione, e
  nella sua definizione non compare alcuna distribuzione. La strozzatura
  $L \ll D$ non fa parte della definizione: è uno dei vincoli che impediscono
  all’autoencoder di apprendere l’identità, e al suo posto si possono usare la
  sparsità del codice, il rumore sull’ingresso o la penalità contrattiva sullo
  jacobiano dell’encoder.
- Con $e_\phi$ e $d_\theta$ affini ed errore quadratico, l’autoencoder ritrova,
  a meno di un cambio di base, il sottospazio affine che passa per la media dei
  dati ed è generato dalle prime $L$ componenti principali
  {cite}`bourlard1988auto,baldi1989neural`: è la PCA della {doc}`sezione su
  riduzione e clustering </MachineLearning/riduzione-clustering>`. Senza il
  termine additivo, su dati non centrati, quel sottospazio passa per l’origine
  e in generale non coincide con quello della PCA. Una non linearità nel
  decoder basta a far cadere il vincolo di affinità, e la superficie ritrovata
  può allora essere curva.
- La ricostruzione riesce: 16,3 nat per cifra, tre quinti dei 27,1 di chi
  dichiara il grigio medio di ogni pixel senza guardare la cifra, con cifre da
  64 pixel compresse in 8 numeri. Il campionamento invece fallisce: un
  codice campionato da una gaussiana adattata ai codici dista dai codici veri
  $2{,}2$ volte la loro spaziatura tipica ($1{,}8$ con covarianza piena).
- La causa è strutturale: l’aggregato $q_\phi(\mathbf{z})$ non è vincolato da
  nulla, e nessun termine della loss penalizza la distanza fra i codici, quindi
  niente si oppone a un latente dilatato e pieno di vuoti.
- Servono allora un prior $p(\mathbf{z})$ dichiarato e un termine che avvicini
  a esso la distribuzione dei codici. La sezione sull’ELBO non aggiunge questo
  termine a mano, ma lo ricava.
```

`````

L’esperimento è riuscito, ma ha risposto a una domanda diversa da quella che ci
eravamo posti. Ottimizzare la sola ricostruzione sperando di ottenere uno
spazio latente ordinato significa scambiare la grandezza che si misura con
quella che si desidera, ed è un errore che si ripresenta spesso, in forme
diverse. La {doc}`sezione sull’ELBO </ModelliLatenti/il-salto-probabilistico>`
tiene la struttura dell'autoencoder, un encoder e un decoder, e corregge questo
scambio.


[^thread]: Il motivo è che le somme in virgola mobile non sono associative:
sommando gli stessi numeri in un ordine diverso, il risultato cambia
nell’ultima cifra. A ogni passo, infatti, il totale parziale viene arrotondato
al numero di cifre che il formato può rappresentare, e quando si somma un
addendo piccolo a un totale grande l’arrotondamento ne perde una parte. Per
andare più veloce, PyTorch divide ogni somma lunga fra i nuclei di calcolo
disponibili e poi ricompone i risultati parziali. Il numero delle parti dipende
da quanti nuclei ha la macchina, e quindi macchine diverse sommano in ordini
diversi. In una rete addestrata per quattromila passi queste differenze
nell’ultima cifra si accumulano, e alla fine diventano visibili. Ad esempio, il
costo di descrizione del $\beta$-VAE a $\beta = 0{,}5$, nella {doc}`sezione sul
latente che si usa </ModelliLatenti/il-latente-che-si-usa>`, vale 6,04 se si
toglie quella riga e si lasciano lavorare quattro nuclei, e 6,03 se sulla stessa
macchina se ne usa uno solo. La regola vale oltre PyTorch: fissare il seme non
basta, perché il seme governa le estrazioni casuali e non l’ordine delle somme.
Un nucleo solo, però, non garantisce le stesse cifre su qualunque computer. Un
processore diverso può avere istruzioni diverse, che sommano in un altro ordine
(lo spiega la {doc}`sezione di analisi numerica </Matematica/analisi-numerica>`),
e dopo migliaia di passi alcuni dei numeri stampati possono cambiare lo stesso.
Usare un solo nucleo ha anche un vantaggio: su tensori piccoli come questi (1797
cifre da 64 numeri) è più veloce, e di parecchio. Dividere il lavoro e
ricomporre i risultati richiede un tempo fisso, che qui si ripete quattromila
volte; e a ogni passo ciascun nucleo riceve una parte di calcolo così piccola
che il tempo per consegnargliela supera il tempo per eseguirla. Il
parallelismo conviene solo quando ciascun nucleo ha abbastanza lavoro da
svolgere.
