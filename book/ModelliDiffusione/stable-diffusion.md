---
titolo_ricerca: "Stable Diffusion: la diffusione nello spazio latente"
descrizione: "Come funziona Stable Diffusion: la diffusione nello spazio latente
  di un autoencoder, l'architettura, la guida del testo e l'ecosistema dei pesi
  aperti."
---
# Lo spazio latente: Stable Diffusion

Il 22 agosto 2022 compare online un file di circa quattro gigabyte. Contiene
i pesi di **Stable Diffusion**, cioè tutto ciò che la rete ha imparato,
rilasciati in forma aperta: chi possiede i pesi possiede il modello. Da quel
rilascio la generazione di immagini è diventata un fenomeno pubblico. Il
modello deriva dai *latent diffusion models* del gruppo di Björn Ommer
all'Università Ludwig Maximilian di Monaco {cite}`rombach2022high`; il gruppo
lo ha sviluppato insieme a Runway e lo ha addestrato con la potenza di calcolo
messa a disposizione da Stability AI.

La novità non sta nella qualità delle immagini: DALL·E 2 e Imagen, usciti
pochi mesi prima, producevano già risultati impressionanti. Sta nelle
condizioni di accesso. Quei modelli restavano nei data center delle aziende
che li avevano costruiti, e si potevano usare solo in misura limitata, dopo
liste d'attesa e attraverso interfacce controllate. Stable Diffusion, invece,
si *scarica*: chiunque può installarlo gratis sul proprio computer, e per
eseguirlo basta la GPU di un computer da videogiochi. La GPU è il processore
grafico, il componente che nei videogiochi disegna le immagini sullo schermo e
che qui esegue i calcoli del modello.

Nel giro di poche settimane i forum si riempiono di immagini generate, e
compaiono interfacce grafiche amatoriali, plugin per Photoshop e Blender e
versioni modificate del modello per ogni esigenza. La generazione di immagini
smette così di essere una dimostrazione da guardare e diventa uno strumento da
usare.

Resta da capire che cosa renda possibile tutto questo dal punto di vista
*tecnico*. La risposta non è un modello più grande ma, al contrario, un dato
più piccolo. [La diffusione smette di operare sui pixel e si sposta su una
rappresentazione compressa dell'immagine, decine di volte più
piccola]{.pt-matita}, sulla quale ogni valutazione della rete è molto più
leggera. Il guadagno si misura in calcoli: con meno numeri da elaborare servono
meno operazioni e meno memoria sulla GPU, e di conseguenza si attende meno.

La compressione è affidata a una rete separata, diversa da quella che toglie
il rumore, e già nota: è il *variational autoencoder* del {doc}`capitolo sui
modelli latenti </ModelliLatenti/overview>`, che la {doc}`sezione sull'ELBO
</ModelliLatenti/il-salto-probabilistico>` deriva per intero. Qui però il
variational autoencoder non serve a generare, che è il compito per cui di
solito lo si costruisce: si limita a comprimere l'immagine e poi a
ricostruirla, mentre a generare è la diffusione.

## Dai pixel allo spazio latente

Nella {doc}`sezione su come funziona la diffusione
</ModelliDiffusione/come-funziona>` un'immagine era una griglia di numeri, uno
per pixel, perché la consideravamo in bianco e nero. Un'immagine a colori ha
invece tre numeri per pixel, uno per ciascuno dei colori con cui uno schermo
compone tutti gli altri (rosso, verde e blu). Un'immagine a colori di
$512 \times 512$ pixel contiene quindi $512 \times 512 \times 3 = 786\,432$
numeri. La rete che predice il rumore, una U-Net {cite}`ronneberger2015u`,
deve elaborarli *tutti* a ogni passo di pulitura, e per una sola immagine i
passi sono centinaia o migliaia. Con le centinaia di macchine di un
laboratorio il calcolo è fattibile; su un computer di casa no.

Questo lavoro, poi, è in buona misura sprecato. La maggior parte dei
786.432 numeri non descrive *che cosa* c'è nell'immagine, ma dettagli
percettivi come la grana dell'intonaco, il rumore minuto del sensore o la
trama del pelo. Su questo fatto si basa da trent'anni la compressione JPEG,
che scarta gran parte dei bit quasi senza che l'occhio se ne accorga. Un
modello di diffusione che lavora sui pixel dedica perciò la maggior parte del
suo sforzo a dettagli che contano poco: quelli ad alta frequenza, cioè le
variazioni minute che cambiano da un pixel al suo vicino. Solo una
frazione del lavoro serve a decidere le cose importanti: dov'è il gatto, dov'è
il muro, da che parte arriva la luce.

L'idea di Robin Rombach, Björn Ommer e colleghi {cite}`rombach2022high` è
dividere il lavoro fra due reti specializzate. La prima impara la
**compressione percettiva** (*perceptual compression*): trasforma i pixel in
una rappresentazione compatta, che conserva il contenuto e scarta i dettagli
che si possono ricostruire. La seconda, il modello di diffusione, impara la
**composizione** dell'immagine all'interno di questo spazio compatto, dove
ogni passo richiede decine di volte meno calcoli.

Questo spazio compatto è lo spazio latente del {doc}`capitolo sui modelli
latenti </ModelliLatenti/overview>`, cioè l'insieme dei valori che può assumere
$\mathbf{z}$, la variabile che non si osserva (latente viene da *latere*, stare
nascosto) e che la rete costruisce da sola. Uno spazio latente compariva anche
nei {doc}`codec neurali </Audio/codec-neurali>`, dove rappresentava il suono.
Qui rappresenta immagini, ma la differenza principale riguarda l'uso che se ne
fa.

In un codec lo spazio latente è soltanto un luogo di passaggio: il segnale vi
entra quando viene compresso e ne esce quando viene ricostruito. [In Stable
Diffusion, invece, lo spazio latente è il luogo in cui si svolge tutta la
diffusione]{.pt-matita}. Da qui il nome dell'architettura, *latent diffusion
models*, di cui Stable Diffusion è l'esempio più noto.

## L'archivista: il variational autoencoder

La rete che comprime è il variational autoencoder (VAE) di Diederik Kingma e
Max Welling {cite}`kingma2014auto`, pubblicato nel 2014, quindi più vecchio
della diffusione moderna e persino delle GAN. Insieme al VAE torna la
metafora della {doc}`sezione su comprimere e ricostruire
</ModelliLatenti/comprimere-e-ricostruire>`: la parte che comprime è un
archivista, e la rappresentazione compatta che produce è la sua scheda; la rete
che ricostruisce è un copista, che a partire dalla scheda ridipinge il quadro.

Del capitolo sui modelli latenti serve qui un solo punto: la differenza fra
l'autoencoder semplice e la sua variante variazionale. L'autoencoder semplice
impara a comprimere e nient'altro, perché l'unico criterio con cui viene
addestrato è la somiglianza fra la copia e l'originale; dal suo spazio latente,
di conseguenza, non si possono estrarre a caso codici da decodificare. Il VAE
aggiunge due elementi: un margine di tolleranza (l'encoder restituisce una
media e una deviazione standard invece di un punto) e una penalità che tiene la
distribuzione dei codici vicina a un centro comune, il prior.

In Stable Diffusion la penalità ha un peso minimo e un solo scopo: impedire
che il latente assuma una scala arbitraria. A dare forma allo spazio in cui
lavora la diffusione sono soprattutto il margine, la compressione
convoluzionale e le due perdite aggiuntive con cui si addestra
l'autoencoder, una percettiva e una avversaria.

```{figure} ../figures/vae-auto-encoding-variational-bayes.svg
:name: fig-vae
:alt: "Schema del variational autoencoder: l'immagine entra nell'encoder, che non produce un punto ma una media e una deviazione standard; da quella distribuzione si campiona un punto nello spazio latente; il decoder riceve il punto campionato e ricostruisce l'immagine. La perdita somma il termine di ricostruzione e il termine che tiene la distribuzione vicina al prior."
:width: 100%

La rete che comprime non restituisce soltanto una scheda, ma una scheda con
un margine di tolleranza: «all'incirca questo, con uno scarto di tanto».
L'idea decisiva è proprio il margine, perché costringe schede vicine a
ridiventare immagini simili. Nel disegno la scheda porta i nomi tecnici: $\mu$
è il valore scritto, $\sigma$ il margine di tolleranza, e il pallino nero è il
punto campionato dentro quel margine, cioè la scheda che si usa davvero.
```

La {numref}`fig-vae` riassume i due elementi che il VAE aggiunge
all'autoencoder. Il primo è il margine $\boldsymbol{\sigma}_\phi$. Il codice
si campiona all'interno del margine, quindi durante l'addestramento il
decoder vede una zona attorno a ogni codice invece di un punto, e impara così
a trasformare codici vicini in immagini simili. Questa proprietà serve alla
diffusione, che si muove nel latente con piccoli spostamenti e deve poter
decodificare anche i punti intermedi.

Il secondo elemento è la penalità, cioè il termine KL dell'ELBO (la sigla sta
per Kullback e Leibler, e il termine è la divergenza che misura quanto i codici
si allontanano dal centro). Il suo peso minimo basta a impedire che il latente
assuma una scala arbitrariamente grande, ma non a portarlo alla scala del
rumore, cioè a varianza 1: per questo servirà una riscalatura.

`````{tab} Elementare

Nel museo dei modelli latenti l'archivista e il copista sono le due metà
della clessidra che nei codec neurali comprimeva il suono. Per ogni quadro
l'archivista scrive una scheda molto più piccola dell'originale, e il copista
deve *ridipingere* il quadro leggendo soltanto quella. Se la copia somiglia
all'originale, vuol dire che la scheda conteneva l'essenziale. I due si
allenano insieme, perché una scheda è buona o cattiva solo rispetto a chi la
deve leggere.

Dopo milioni di prove su milioni di quadri, l'archivista ha imparato che cosa
annotare (il soggetto, la composizione, i colori dominanti) e che cosa
tralasciare, come la grana della tela o le singole pennellate dello sfondo.
Può tralasciarle non perché il copista se le ricordi, ma perché le inventa da
sé, e una grana di tela vale l'altra.

In Stable Diffusion il quadro è fatto di 786.432 valori e la scheda di
16.384, cioè quarantotto volte meno. Il numero 16.384 deriva da una scelta di
progetto: la scheda è una griglia di 64 caselle per lato, contro le 512
dell'immagine (otto volte meno per lato), con quattro numeri in ogni casella,
e $64 \times 64 \times 4$ fa appunto 16.384.

La compressione, però, perde informazione, e ciò che l'archivista non ha
annotato non può più recuperarlo nessuno: [la scheda fissa il limite massimo
della qualità finale]{.pt-matita}. Quattro numeri per casella bastano per un
gatto su un muro, ma non per una scritta leggibile, per un volto in secondo
piano o per una mano con cinque dita. Se il copista inventa la grana della
tela nessuno se ne accorge; se inventa le lettere di un'insegna, se ne
accorgono tutti. I modelli successivi hanno alzato questo limite mettendo più
numeri in ogni casella.

L'aggettivo «variational» del nome, in italiano «variazionale», corrisponde a
due regole che tengono in ordine l'archivio. La prima vuole che la scheda
descriva una *nuvola di possibilità* («un gatto nero più o meno così») invece
di fissare il quadro in un punto esatto. La seconda vuole che tutte le schede
stiano raccolte attorno a uno stesso centro, così che si sappia in quale zona
cercarle. In Stable Diffusion la seconda regola è applicata in modo molto
blando: chiede soltanto che le schede non si disperdano all'infinito.

Queste due regole, però, non bastano a fare dell'archivio un luogo da cui
prendere schede a caso. La regola del centro avvicina le schede una alla
volta, e non garantisce che tutte insieme riempiano l'intera zona. Restano
così dei vuoti in cui nessuna scheda è mai finita, e se si prende a caso una
scheda in uno di questi vuoti il copista la trasforma in una macchia, perché
lì non ha mai imparato niente. Da solo, quindi, il VAE è un generatore
mediocre. In Stable Diffusion il problema non si pone, perché all'archivista
non si chiede di inventare quadri nuovi: la scheda su cui fermarsi la sceglie
il restauratore, che interviene dopo e non sceglie a caso.

`````

`````{tab} Superiore

Un VAE è una coppia di reti. L’encoder associa al dato $\mathbf{x}$ non un
punto ma una distribuzione sul latente, $q_\phi(\mathbf{z} \mid \mathbf{x}) =
\mathcal{N}\big(\mathbf{z};\, \boldsymbol{\mu}_\phi(\mathbf{x}),\,
\mathrm{diag}\big(\boldsymbol{\sigma}_\phi^2(\mathbf{x})\big)\big)$, con
covarianza diagonale, cioè con una varianza propria per ogni componente e non
con un unico valore comune a tutte. Il decoder definisce $p_\psi(\mathbf{x}
\mid \mathbf{z})$, cioè la ricostruzione a partire dal codice. I suoi parametri
si indicano con $\psi$ perché $\theta$ designa già quelli della rete di
diffusione $\boldsymbol{\epsilon}_\theta$; le due reti sono distinte e si
addestrano separatamente. Sul latente si impone un prior semplice,
$p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I})$, e l'addestramento
massimizza l’ELBO (*evidence lower bound*):

$$
\mathrm{ELBO}(\psi, \phi; \mathbf{x}) =
\mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}\!\big[\log p_\psi(\mathbf{x} \mid \mathbf{z})\big]
- D_{KL}\!\big(q_\phi(\mathbf{z} \mid \mathbf{x}) \,\|\, p(\mathbf{z})\big),
$$

dove il primo termine premia la fedeltà della ricostruzione e il secondo, la
divergenza di Kullback–Leibler vista nei richiami di matematica, penalizza
gli encoder che si allontanano dal prior. Il termine KL tiene aperto il
margine $\boldsymbol{\sigma}_\phi$, senza il quale il campionamento
degenererebbe in un punto, e raccoglie le $q_\phi$ attorno al prior. Dal
margine deriva la continuità: codici vicini vengono decodificati in dati
simili. Dal fatto che le distribuzioni siano raccolte attorno al prior deriva
invece la possibilità di sapere dove campionare $\mathbf{z}$ senza doverne
stimare la distribuzione. In altri termini, l'obiettivo è che ogni regione con
probabilità apprezzabile sotto il prior venga decodificata in un dato
plausibile. Con la convenzione per cui $\mathcal{L}$ si minimizza, la
perdita corrispondente è $\mathcal{L} = -\mathrm{ELBO}$. La derivazione, che
presenta l'ELBO come limite inferiore della log-verosimiglianza, sta nella
sezione sull'ELBO; qui interessa soltanto il ruolo dei due termini.

Del capitolo sui modelli latenti va richiamato anche il limite del VAE,
perché in Stable Diffusion determina una scelta di progetto. Si tratta dello
{doc}`scarto fra prior e posterior aggregata
</ModelliLatenti/il-salto-probabilistico>`: un $\mathbf{z}$ campionato dal
prior finisce anche in regioni che il decoder ha visto poco
{cite}`hoffman2016elbo,rosca2018distribution`. Stable Diffusion aggira il
problema senza risolverlo: al VAE non si chiede affatto di generare, e il
peso del termine KL è tenuto molto piccolo, perché la fedeltà della
ricostruzione conta più della somiglianza al prior; a stabilire che cosa esce
dal latente è la diffusione, non il decoder da solo.

Il VAE di Stable Diffusion è convoluzionale e riduce ogni lato dell'immagine
di un fattore $f = 8$, con 4 canali latenti: si passa da
$512 \times 512 \times 3$ a $64 \times 64 \times 4$, cioè da $786\,432$ a
$16\,384$ valori, con un fattore di riduzione pari a 48.

Il fattore $f$ è il primo parametro che Rombach e colleghi esplorano, sui
valori $f \in \{1, 2, 4, 8, 16, 32\}$. Con $f$ piccolo la diffusione resta
quasi nello spazio dei pixel, e ne conserva il costo computazionale; con
$f = 32$ la compressione perde troppa informazione. L'intervallo utile va da
4 a 16, e Stable Diffusion sceglie 8.

Per evitare che il latente assuma una scala arbitraria, l'articolo prova due
regolarizzazioni. La prima, *KL-reg*, è una penalità KL verso
$\mathcal{N}(\mathbf{0}, \mathbf{I})$ con peso dell'ordine di $10^{-6}$: con
un peso così piccolo l'autoencoder è un VAE poco più che di nome, e il latente
non arriva a varianza unitaria.
La seconda, *VQ-reg*, è uno strato di quantizzazione vettoriale come nel
{doc}`VQ-VAE </ModelliLatenti/il-latente-che-si-usa>`. Stable Diffusion usa
la prima. In tutti e due i casi l'autoencoder è addestrato anche con una
perdita percettiva e una avversaria, cioè con un discriminatore in stile GAN
come nella {doc}`sezione sull’addestramento avversario </GAN/come-funziona>`,
e le due perdite mantengono nitide le ricostruzioni {cite}`rombach2022high`.

L'autoencoder, tuttavia, non va considerato un semplice dettaglio di
efficienza: la compressione è distruttiva, e il danno che produce è
misurabile e definitivo. Tutto ciò che il decoder non sa ricostruire è
perduto prima ancora che la U-Net entri in gioco; di conseguenza [la capacità
di ricostruzione dell'autoencoder è un limite superiore alla qualità
dell'intero sistema]{.pt-matita}, che nessuna quantità di diffusione può
superare. Rombach e colleghi lo includono fra i limiti dichiarati del metodo,
e la conferma più chiara arriva dai loro stessi successori: a parità di $f$,
portare i canali latenti da 4 a 16 migliora nettamente ogni misura di
ricostruzione, ed è una delle scelte di Stable Diffusion 3
{cite}`esser2024scaling`, di cui tratta la {doc}`sezione sui Diffusion
Transformer </ModelliDiffusione/diffusion-transformer>`. Anche le due perdite
aggiuntive vanno lette così: con esse il decoder non si limita a ricostruire,
ma sceglie che cosa è plausibile ricostruire, cioè compie un'operazione
diversa dalla ricostruzione, con conseguenze proprie.

`````

## L'architettura di Stable Diffusion: la ricetta in quattro mosse

Finora è rimasto in disparte un elemento: il testo. Le fotografie con cui si
addestrano questi modelli non sono immagini isolate, ma sono accompagnate da
una didascalia («un gatto nero seduto su un muro»), raccolta insieme
all'immagine dal sito da cui proviene. Grazie alle didascalie il modello
impara ad associare le parole alle cose, e da questa associazione dipende la
possibilità di indicargli per iscritto che cosa disegnare.

Una rete, però, non elabora parole ma numeri. Il compito di tradurre le
parole in numeri spetta a una rete separata, CLIP, quella della
{doc}`sezione su come si allineano due spazi
</VisioneLinguaggio/allineare-due-spazi>`, che qui viene usata così com'è.

La {numref}`fig-latent-diffusion` mette in fila tutti i componenti: la rete
che comprime, lo spazio latente in cui avviene la diffusione, il testo che
entra lateralmente e la rete che riporta ai pixel. Quanto all'ordine
dell'addestramento, l'autoencoder si addestra *prima*, da solo, e poi viene
**congelato**: i suoi pesi non si aggiornano più mentre si addestra la rete
di diffusione. Questa rete, infatti, deve imparare su latenti prodotti da un
encoder che non cambia; se l'encoder cambiasse, il bersaglio si sposterebbe a
ogni aggiornamento.

```{figure} ../figures/latent-diffusion.svg
:name: fig-latent-diffusion
:alt: "Pipeline di Stable Diffusion: un'immagine 512 per 512 per 3 passa dall'encoder VAE che la comprime in un latente 64 per 64 per 4; nel riquadro dello spazio latente una U-Net toglie il rumore in T passi, mentre il prompt, trasformato dal text encoder CLIP, entra nella U-Net attraverso la cross-attention; il decoder VAE riconverte il latente ripulito in un'immagine."
:width: 100%

La pipeline di Stable Diffusion. La diffusione non opera mai sui pixel ma sul
latente compresso, e a ogni passo consulta la richiesta scritta dall'utente,
che entra lateralmente.
```

`````{tab} Elementare

Il procedimento si compone di quattro mosse. Nella prima l'archivista
comprime ogni fotografia dell'archivio di addestramento nella sua scheda, e da
quel momento si lavora soltanto sulle schede. Nella seconda il restauratore
fa il suo solito lavoro (sporca di rumore e impara a indicare il disturbo), ma
su schede da 16.384 numeri invece che su quadri da 786.432: è come restaurare
cartoline anziché affreschi. [Ogni giro di domanda e risposta richiede decine
di volte meno lavoro]{.pt-matita}. Il risparmio non è proprio di quarantotto
volte: quarantotto dice di quante volte si riducono i numeri, non i calcoli, e
la rete che lavora sulle schede è progettata apposta per loro,
invece di essere quella dei quadri in formato ridotto.

Prima di arrivare sul tavolo del restauratore, però, le schede vanno
convertite: si moltiplicano tutte per uno stesso numero fisso, 0,18215, poco
meno di un quinto. Il restauratore dosa lo sporco pensando a numeri di una
certa grandezza, mentre dall'archivio le schede escono con numeri cinque
volte e mezzo più grandi (cinque volte e mezzo è 1 diviso 0,18215). Se si
salta la conversione, il restauratore riceve schede su cui la stessa dose di
sporco si vede appena, e si allena su un problema più facile di quello reale.

Nella terza mossa, mentre pulisce, il restauratore tiene sul tavolo la
commissione scritta dal cliente («un gatto nero che salta sul muro, in
acquerello») e a ogni pennellata la consulta, soffermandosi sulle parole che
servono in quel momento: «nero» quando decide i toni, «acquerello» quando
decide il tratto. È lo stesso sguardo selettivo dell'interprete della
traduzione automatica, che si ritrova poi nei Transformer: lì collegava due
lingue, qui collega le parole all'immagine. La commissione ha anche un nome
tecnico, prompt: è la frase che si scrive nella casella di un generatore di
immagini.

Nella quarta mossa, finita la pulitura, si annulla la conversione iniziale e
la scheda passa al copista, che ridipinge il quadro a piena risoluzione.

Per generare un'immagine nuova si parte, come sempre, dalla fine: una scheda
di puro rumore estratto a caso, che non è mai appartenuta a nessun quadro.
All'inizio non è una scheda buona, e nessuno pretende che lo sia: lo diventa
durante la pulitura. Il restauratore la pulisce passo dopo passo, con la
commissione sotto gli occhi, e il copista trasforma il risultato in pixel. Il
gatto in acquerello che ne esce non esisteva da nessuna parte, né come quadro
né come scheda.

`````

`````{tab} Superiore

In termini formali, le quattro componenti sono le seguenti.

**1. Compressione.** L'encoder congelato porta ogni immagine nel latente
attraverso la distribuzione definita in precedenza, e non attraverso una
funzione: il latente di addestramento si campiona,
$\mathbf{z} \sim q_\phi(\cdot \mid \mathbf{x})$, con
$\mathbf{z} \in \mathbb{R}^{64 \times 64 \times 4}$ per $\mathbf{x} \in
\mathbb{R}^{512 \times 512 \times 3}$. Per brevità scriveremo
$\mathrm{Enc}(\mathbf{x})$, ricordando che dietro questa notazione c'è un
campionamento, e $\mathrm{Dec}(\mathbf{z})$ per la media di
$p_\psi(\mathbf{x} \mid \mathbf{z})$, cioè per la ricostruzione.

**2. Diffusione nel latente.** Il processo diretto e quello inverso hanno la
stessa forma di quelli di DDPM, applicati a $\mathbf{z}$ anziché a
$\mathbf{x}$, ma lo schedule è diverso. In Stable Diffusion 1.x
$\sqrt{\beta_t}$ cresce linearmente da $\sqrt{0{,}00085}$ a $\sqrt{0{,}012}$
su $T = 1000$ passi: lo schedule è molto più dolce di quello lineare di DDPM,
e ne segue $\bar{\alpha}_T \approx 0{,}0047$ invece di $4 \cdot 10^{-5}$.
All'ultimo passo sopravvive ancora quasi il 7% dell'ampiezza del latente, e il
rumore puro da cui parte la generazione differisce dalla marginale su cui la
rete si è addestrata. È il problema del rapporto segnale-rumore terminale non
nullo, di cui parla la {doc}`sezione sul flow matching
</ModelliDiffusione/flow-matching>`.

Un secondo problema riguarda la scala del latente. Come aveva già anticipato
la {doc}`spirale in miniatura </ModelliDiffusione/come-funziona>`, lo
schedule *variance-preserving* presuppone dati a varianza unitaria, e il
latente del VAE non ha questa proprietà. LDM riscala quindi il latente per la
deviazione standard misurata sui latenti, che è un solo numero e non uno per
canale; in Stable Diffusion 1.x la costante di riscalatura vale $0{,}18215$,
cioè l'inverso di quella deviazione standard. La riscalatura non è un ritocco
marginale: Rombach e colleghi documentano che il rapporto segnale-rumore
indotto dalla scala del latente incide sensibilmente sul risultato, e senza
riscalatura l'intera taratura dello schedule sarebbe sbagliata. Dopo la
riscalatura, la U-Net $\boldsymbol{\epsilon}_\theta$ è addestrata a predire il
rumore con la solita regressione, ora condizionata anche dal testo $c$:

$$
\mathcal{L}_{\mathrm{LDM}} =
\mathbb{E}_{\mathbf{z},\, c,\, \boldsymbol{\epsilon},\, t}\!\left[\,
\big\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\big(\mathbf{z}_t,\, t,\, \tau(c)\big)
\big\rVert^2 \,\right],
$$

dove $\mathbf{z}_t$ è il latente rumoroso al passo $t$,
$\boldsymbol{\epsilon}$ il rumore iniettato e $\tau$ il text encoder. [Ogni
valutazione della rete opera su $16\,384$ valori invece che su
$786\,432$]{.pt-matita}, e da qui deriva il vantaggio dello spazio latente.

Il fattore 48, però, è il rapporto fra il numero di valori, non fra il numero
di operazioni. Il costo di una convoluzione cresce con il numero di posizioni
spaziali, che diminuiscono di $f^2 = 64$ volte; quello della self-attention
cresce con il quadrato di quel numero, e le coppie di posizioni sono $f^4 =
4096$ volte di meno. Il 48, invece, è $64 \cdot 3/4$, perché i canali passano
da 3 a 4. La U-Net che opera sul latente, infine, è dimensionata per il
latente, e non è quella dei pixel in scala ridotta.

**3. Condizionamento testuale.** $\tau$ è il text encoder di CLIP
{cite}`radford2021learning`, il modello contrastivo della {doc}`sezione su come
si allineano due spazi </VisioneLinguaggio/allineare-due-spazi>`. Il text
encoder è congelato e trasforma il prompt in una sequenza di 77 embedding da
768 dimensioni; 77 è la lunghezza fissa della finestra di CLIP, e i prompt più
corti vengono riempiti fino a quella lunghezza. Gli embedding entrano nella
U-Net attraverso strati di cross-attention inseriti a più risoluzioni, con la
stessa formula del capitolo sui Transformer:

$$
\begin{gathered}
\mathrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) =
\mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)
\mathbf{V},
\\[4pt]
\mathbf{Q} = h(\mathbf{z}_t)\, \mathbf{W}_Q, \quad
\mathbf{K} = \tau(c)\, \mathbf{W}_K, \quad
\mathbf{V} = \tau(c)\, \mathbf{W}_V,
\end{gathered}
$$

dove $h(\mathbf{z}_t)$ sono le mappe di attivazione intermedie della U-Net
appiattite in sequenza, $\tau(c)$ gli embedding del prompt e $\mathbf{W}_Q$,
$\mathbf{W}_K$, $\mathbf{W}_V$ proiezioni apprese, che moltiplicano a destra
le sequenze secondo la convenzione per righe del capitolo sui Transformer (un
token per riga). Come nel decoder del Transformer originale, le query
provengono da ciò che si sta generando, mentre le key e le value provengono
dalla sorgente da consultare; qui, però, ciò che si genera è un'immagine e la
sorgente è una frase.

**4. Decodifica.** Al termine della catena inversa la riscalatura del punto 2
va annullata, perché il decoder è stato addestrato sui latenti non
riscalati; poi il decoder riporta ai pixel il latente ottenuto:
$\hat{\mathbf{x}} = \mathrm{Dec}(\mathbf{z}_0 / 0{,}18215)$.

Quanto agli ordini di grandezza, Stable Diffusion v1 ha una U-Net da circa
860 milioni di parametri e un text encoder da 123 milioni (congelato), ed è
addestrato su sottoinsiemi in lingua inglese di LAION-5B, filtrati per
qualità estetica. LAION-5B è un catalogo aperto di oltre cinque miliardi di
coppie immagine–didascalia raccolte dal web.

`````

Fra addestramento e uso c'è un'asimmetria, che si misura in quantità di
calcolo e non in denaro. *Addestrare* Stable Diffusion è rimasto
un'impresa da data center: la documentazione del modello dichiara
centocinquantamila ore di calcolo su GPU professionali, l'equivalente di una
GPU sola accesa per diciassette anni (in realtà le GPU erano 256, distribuite
su 32 macchine da otto, e hanno lavorato per poco più di tre settimane).
*Usarlo*, grazie alla compressione nello spazio latente, richiede invece
quattro gigabyte di memoria sulla GPU e qualche secondo di attesa: il file dei
pesi, caricato a mezza precisione, ne occupa circa due, e gli altri due
servono ai calcoli. Ad allargare la cerchia di chi può servirsi del modello è
stato il costo dell'uso, non quello dell'addestramento.

## Quanto dare retta alla richiesta

Resta da stabilire *quanto* l'immagine debba obbedire alla richiesta. Il
condizionamento al testo, da solo, funziona più come un suggerimento che come
un ordine: lasciato libero, il modello tende a produrre immagini plausibili che
rispettano il testo solo in parte. Ad esempio, il gatto c'è, ma l'acquerello si
è perso. Il correttivo standard, usato da Stable Diffusion e da quasi tutti i
modelli che generano immagini su richiesta, si chiama **classifier-free
guidance** (letteralmente «guida senza classificatore»; da dove venga il nome
si vedrà fra poco). È stato proposto da Jonathan Ho e Tim Salimans
{cite}`ho2022classifier`, ed è di una semplicità sorprendente. La
{numref}`fig-guida-due-direzioni` lo mostra per intero.

```{figure} ../figures/guida-due-direzioni.svg
:name: fig-guida-due-direzioni
:alt: Da uno stesso punto partono tre frecce. La grigia, verticale, è la direzione che la rete indica quando la richiesta scritta non c'è, cioè il caso con peso zero. La verde è la direzione con la richiesta, il caso con peso uno: è lunga uguale e spostata di appena sette gradi, tanto che le due quasi si sovrappongono, e la distanza fra le due punte, marcata da una graffa, è tutto il contributo del testo. Quel contributo viene ripetuto lungo una linea tratteggiata, dove sette pallini segnano le prime sette ripetizioni e la punta cade mezzo passo più in là. Lì arriva la terza freccia, spessa e color terracotta, che parte dallo stesso punto ed è la direzione seguita davvero con peso sette e mezzo: è molto più inclinata delle prime due.
:width: 100%

Le due direzioni che la rete indica nello stesso punto: quella che tiene conto
solo di «una figura credibile» e quella che tiene conto anche della richiesta
scritta. Le due direzioni quasi coincidono, e la piccola differenza fra loro è
l'intero contributo del testo. La direzione seguita è la prima più quella
differenza ripetuta sette volte e mezzo, il peso predefinito di Stable
Diffusion. Nel disegno il divario fra le due direzioni è scelto in modo
arbitrario: il suo valore reale dipende dal modello e dal punto.
```

`````{tab} Elementare

Tutto comincia durante l'addestramento: circa una volta su dieci, al modello
la commissione viene *nascosta*. In questo modo il modello impara due compiti
insieme: disegnare «un'immagine plausibile qualunque» quando non ha
indicazioni, e disegnare «quello che dice il testo» quando le ha.

Durante la generazione, allora, a ogni passo puoi porre la domanda due volte e
ottenere due risposte, a patto di fare il lavoro due volte. Il cartello della
salita, quello che indica in quale direzione ritoccare l'immagine per
renderla più credibile, si sdoppia: un cartello dice «per una figura
credibile, va’ di là», l'altro dice «per una figura credibile *e che rispetta
la richiesta*, va’ di là». Ciascuno dei due cartelli funziona come una
bussola, e le due bussole non indicano la stessa direzione.

Le due direzioni sono però quasi uguali, e la piccola differenza fra loro è
tutto ciò che il testo aggiunge. La prima bussola dice «nord», la seconda dice
«nord, con un leggero scarto verso est»: quello scarto verso est è il
contributo della richiesta. Prima di questo metodo si seguiva soltanto la
seconda bussola, e così l'indicazione del testo pesava pochissimo sul totale.
La rete spinge soprattutto verso «un'immagine credibile», e «acquerello» è una
spinta minima dentro quella spinta grande, tanto piccola che finisce per
perdersi: il gatto viene dipinto a olio.

L'idea di Ho e Salimans è [prendere quello scarto verso est e
moltiplicarlo]{.pt-matita}: non un passo, ma sette passi e mezzo verso est, e
poi camminare verso nord-est. Il numero per cui si moltiplica lo scarto prende
il nome di **peso della guida**, $w$, e sette e mezzo è il valore che Stable
Diffusion usa di serie.

Con $w = 1$ lo scarto non viene amplificato, e si ottiene il gatto a olio di
prima. Sotto l'uno il modello è più libero: produce immagini varie e tiene
poco conto della richiesta, fino a $w = 0$, dove la richiesta viene ignorata
del tutto e si segue soltanto la prima bussola. Sopra l'uno, invece, il
modello ubbidisce di più e inventa di meno. Esagerando, ben oltre il 7 e
mezzo, l'immagine viene «sovracotta», con colori saturi, contrasti duri e
composizioni tutte uguali.

Se si misura quanto le immagini generate somigliano alle fotografie vere, il
valore migliore del peso risulta molto più basso, e a sette e mezzo la
somiglianza è già peggiorata. Sette e mezzo resta però il valore di serie:
ciò che si ottiene con un peso così alto si vede a occhio più che nelle
misure.

Resta da spiegare il nome. Un classificatore è una rete che guarda
un'immagine e dice che cosa contiene («questo è un gatto»). Il metodo
precedente, del 2021 (lo stesso lavoro in cui la diffusione aveva battuto le
GAN), addestrava un classificatore a parte per spingere la generazione verso
la categoria voluta: una soluzione costosa, che aggiungeva un componente da
mantenere. Ho e Salimans ottengono lo stesso effetto con due risposte della
rete che c'è già, e da qui viene il nome *classifier-free*, «senza
classificatore».

I **negative prompt** applicano la stessa idea al contrario: al posto della
bussola «qualunque cosa» ne metti una che punta verso ciò che *non* vuoi
(«sfocato, deforme, con una scritta sopra»), e cammini allontanandoti da
quella direzione.

`````

`````{tab} Superiore

Durante l'addestramento il condizionamento viene azzerato con probabilità
fissa (*condition dropout*, circa $0{,}1$ in Stable Diffusion), così che la
stessa rete apprenda sia $\boldsymbol{\epsilon}_\theta(\mathbf{z}_t, c)$ sia il
caso non condizionato $\boldsymbol{\epsilon}_\theta(\mathbf{z}_t, \varnothing)$,
dove $\varnothing$ indica il prompt vuoto. [In inferenza le due predizioni si
combinano per estrapolazione]{.pt-matita}:

$$
\tilde{\boldsymbol{\epsilon}}_\theta(\mathbf{z}_t, c) =
\boldsymbol{\epsilon}_\theta(\mathbf{z}_t, \varnothing)
+ w \big( \boldsymbol{\epsilon}_\theta(\mathbf{z}_t, c) - \boldsymbol{\epsilon}_\theta(\mathbf{z}_t, \varnothing) \big),
$$

dove $\tilde{\boldsymbol{\epsilon}}_\theta$ è la predizione di rumore
effettivamente usata dal campionatore, $c$ il prompt e $w$ il **peso della
guida**. Con $w = 1$ si recupera la predizione condizionata; con $w > 1$ ci si
spinge *oltre*, lungo la direzione che separa il condizionato dal non
condizionato. Nella parametrizzazione originale di Ho e Salimans il
coefficiente è scritto $1 + w$: la formula è la stessa, ma il valore numerico
cambia, e il $7{,}5$ usato qui corrisponde a $w = 6{,}5$ nel loro articolo.

Raccogliendo i termini secondo il peso, la stessa combinazione si scrive

$$
\tilde{\boldsymbol{\epsilon}}_\theta(\mathbf{z}_t, c) =
w\, \boldsymbol{\epsilon}_\theta(\mathbf{z}_t, c)
+ (1 - w)\, \boldsymbol{\epsilon}_\theta(\mathbf{z}_t, \varnothing),
$$

e questa forma rende leggibile l'intero intervallo dei valori. Fra $0$ e $1$
la combinazione è una media pesata delle due predizioni: $w = 0$ ignora del
tutto il prompt, $w = 1$ usa la sola predizione condizionata. Sopra l'uno il
peso della predizione non condizionata diventa negativo, e non ci si limita
più a seguire il testo: ci si allontana da «un'immagine plausibile
qualunque».

La differenza fra le due predizioni si può collegare a un classificatore, ma il
collegamento va inteso come un'ispirazione e non come un'interpretazione.
Questa differenza approssima $-\sqrt{1-\bar{\alpha}_t}\,\nabla_{\mathbf{z}_t}
\log p(c \mid \mathbf{z}_t)$, con il fattore *negativo* che lega
$\boldsymbol{\epsilon}$ e score nella sezione sotto il cofano. Punta quindi nel
verso opposto al gradiente: quando la si somma alla predizione di rumore, che
il campionatore poi sottrae, si sale su $\log p(c \mid \mathbf{z}_t)$. È lo
stesso effetto che la *classifier guidance* di {cite}`dhariwal2021diffusion`
otteneva addestrando un classificatore esterno, e da qui viene il nome «senza
classificatore».

La formula, però, suggerisce una conclusione che gli autori del metodo negano
esplicitamente, cioè che esista un classificatore implicito. Poiché
$\boldsymbol{\epsilon}_\theta$ è una rete non vincolata, il campo
$\tilde{\boldsymbol{\epsilon}}_\theta$ in generale non è conservativo, e non
esiste quindi alcun potenziale (nessuna log-verosimiglianza di
classificatore) di cui esso sia il gradiente. È l'argomento di Ho e Salimans
nell'articolo già citato; gli autori aggiungono che il passo lungo
$\tilde{\boldsymbol{\epsilon}}_\theta$ non può essere letto come un attacco
avversario a un classificatore di immagini. Il «classificatore implicito» è
dunque un aiuto al ragionamento, e non un oggetto che esiste da qualche
parte.

C'è poi una seconda conseguenza, che le interfacce non dichiarano mai: per $w >
1$ il campionatore non campiona più da $p(\mathbf{x} \mid c)$, e nemmeno dalla
distribuzione «inclinata» $p(\mathbf{x})\,p(c \mid \mathbf{x})^w$ che di solito
si cita per giustificare la formula {cite}`bradley2024classifier`. La
{doc}`sezione sulla guida </ModelliDiffusione/guida>` misura che cosa la guida
faccia alla distribuzione, su un caso in cui tutto si calcola a mano. Il valore
predefinito $w = 7{,}5$ sta ben oltre il punto in cui la somiglianza statistica
con i dati veri comincia a peggiorare: è un iperparametro che regola la
preferenza, non la qualità, e la distinzione conta ogni volta che si valuta un
modello con una metrica invece che a occhio.

I costi della guida sono dunque di tre tipi. Sul piano computazionale la guida
richiede due valutazioni della U-Net per ogni passo, in pratica un batch di
due. Sul piano statistico, al crescere di $w$ aumenta l'aderenza al prompt ma
cala la diversità dei campioni, con saturazione e artefatti per valori estremi:
è il compromesso fra fedeltà e varietà misurato sistematicamente nell'articolo
{cite}`ho2022classifier`. Sul piano concettuale, infine, si perde la garanzia
di campionare da una distribuzione definita. Il *negative prompt* delle
interfacce comuni è la stessa formula con $\varnothing$ sostituito da un prompt
negativo $c_{\mathrm{neg}}$, e l'estrapolazione allontana il campione da esso.

`````

## Poche righe di Python

Nessuno, in pratica, riscrive da zero l'intera pipeline: la si usa attraverso
la libreria `diffusers` di Hugging Face, che funziona su PyTorch e riunisce in
un unico oggetto il VAE, la U-Net, il text encoder di CLIP e il campionatore
(`pip install diffusers transformers accelerate`). Al primo avvio la libreria
scarica i pesi, che occupano qualche gigabyte. Così com'è scritto, il codice
richiede una GPU NVIDIA con circa quattro gigabyte di memoria, perché la riga
`pipe.to("cuda")` vi trasferisce il modello. Per usare la CPU basta togliere
quella riga e anche `torch_dtype`, cioè tornare alla precisione piena, che lì
è la scelta sicura e raddoppia la memoria; l'esecuzione, però, è molto più
lenta. Chi non dispone
di una GPU adatta può leggere il codice senza eseguirlo, perché ciò che conta
capire sta nei nomi delle opzioni.

```{code-block} python
:class: pt-non-eseguibile

import torch
from diffusers import StableDiffusionPipeline

# carica l'intera pipeline (VAE + U-Net + CLIP + campionatore)
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16,  # mezza precisione: meno memoria
)
pipe = pipe.to("cuda")          # sposta tutto sulla GPU

immagine = pipe(
    prompt="a black cat jumping on a wall, watercolor",
    negative_prompt="blurry, deformed, watermark",
    guidance_scale=7.5,         # il peso w della guidance
    num_inference_steps=50,     # i passi di denoising nel latente
).images[0]

immagine.save("gatto_acquerello.png")
```

Il prompt è scritto in inglese perché i modelli della famiglia SD v1 sono
addestrati su didascalie in inglese, e con altre lingue i risultati
peggiorano sensibilmente. Quanto ai cinquanta passi, non sono quelli del
campionamento ancestrale di DDPM: il procedimento che questo modello usa di
serie è PNDM, un metodo multipasso che percorre l'ODE del flusso di
probabilità. Basta una riga per sostituirlo con uno dei metodi della
{doc}`sezione sui campionatori veloci </ModelliDiffusione/campionatori-veloci>`:
per DPM-Solver++ si assegna a `pipe.scheduler` un
`DPMSolverMultistepScheduler` costruito con
`from_config(pipe.scheduler.config)`. Infine, se la memoria non basta,
`pipe.enable_model_cpu_offload()` tiene sulla GPU un componente del modello
alla volta e lascia gli altri nella memoria del computer: la generazione
diventa più lenta, ma il picco di memoria scende di molto.

## L'onda lunga dei pesi aperti

[Il rilascio dei pesi ha reso possibile qualcosa che nessuna API
consente]{.pt-matita}: chiunque ha potuto *modificare* il modello. Nel giro di
qualche mese è nato così un ecosistema di personalizzazioni leggere. Con LoRA
{cite}`hu2022lora`, una tecnica nata per i modelli di linguaggio e la stessa
del {doc}`post-training dei Transformer </Transformers/post-training>`, si
specializza il modello su uno stile o su un soggetto senza modificarlo per
intero: accanto ai pesi originali, che restano fermi, si addestrano due
matrici molto più piccole che ne correggono l'uscita. Il file da condividere
pesa qualche megabyte invece di qualche gigabyte, e per questo gli stili si
scambiano con grande facilità. Con **ControlNet** {cite}`zhang2023adding`,
invece, si vincola la generazione a uno schizzo, a una posa o a una mappa di
profondità forniti dall'utente; una mappa di profondità è un'immagine in cui
ogni pixel indica quanto è lontano il punto corrispondente. Queste due
tecniche sono il motivo per cui attorno a Stable Diffusion esiste una
comunità, e non solo un insieme di utenti.

Delle versioni successive qui interessa soltanto l'evoluzione
dell'architettura. Le prime versioni rifiniscono l'impianto senza cambiarlo;
in seguito lo si ingrandisce, con una rete più capiente, due text encoder
invece di uno e una risoluzione nativa doppia; infine, nel 2024, la U-Net
viene sostituita da un Transformer. Chi ha letto il {doc}`capitolo sui
Transformer </Transformers/overview>` poteva aspettarselo, perché la stessa
sostituzione era già avvenuta nella traduzione e nella visione; che
funzionasse anche qui, però, non era affatto scontato.

## Un controllo che parte da zero

Una richiesta scritta stabilisce che cosa disegnare, ma non dove: «un gatto
che salta su un muro» lascia decidere al modello la posa del gatto,
l'inquadratura e la forma del muro. ControlNet, di Lvmin Zhang, Anyi Rao e
Maneesh Agrawala {cite}`zhang2023adding`, aggiunge a un modello già
addestrato un secondo ingresso, un'immagine di controllo (i contorni di uno
schizzo, lo scheletro di una posa, una mappa di profondità), senza cambiare
nemmeno uno dei pesi del modello.

Il metodo si basa su due accorgimenti. Il primo è una **copia allenabile**
(*trainable copy*) di metà della U-Net. Come spiega la {doc}`sezione su come
funziona la diffusione </ModelliDiffusione/come-funziona>`, la U-Net lavora
in due fasi: una metà riduce progressivamente la griglia del latente, da
$64\times64$ a $8\times8$, l'altra la riporta a $64\times64$, e le
connessioni di salto trasmettono dall'una all'altra i dettagli di ogni
livello.

ControlNet copia la prima metà, quella che riduce la griglia, e le fornisce
in più l'immagine di controllo. Questa metà si chiama anche codificatore
della U-Net, ma non ha niente in comune con l'encoder del VAE, che sta fuori
dalla U-Net e trasforma l'immagine in latente prima che la diffusione
cominci.

Il secondo accorgimento consiste nelle **convoluzioni a zero** (*zero
convolutions*), strati i cui pesi all'inizio valgono zero e attraverso i quali
le uscite della copia entrano nella rete originale lungo le connessioni di
salto.

`````{tab} Elementare

Il restauratore è bravissimo, e non lo si vuole rimandare a scuola.
Riaddestrarlo costerebbe moltissimo, e se si ritoccassero tutti i suoi numeri
su pochi esempi nuovi, ciascuno un quadro con il suo schizzo, si guasterebbero
anche quelli che gli servono per il resto del lavoro. Si vuole soltanto che
impari a seguire uno schizzo. Il suo lavoro ha due fasi: prima si allontana
dalla scheda e ne vede le forme grandi, poi si riavvicina per scrivere la
risposta punto per punto, e dei ponti gli riportano gli appunti presi a ogni
distanza.

Al restauratore si affianca allora un apprendista, che nella prima fase, quella
in cui ci si allontana, è la sua copia esatta, e che in più guarda lo schizzo,
rimpicciolito alle dimensioni di una scheda. Si sceglie una copia, e non un
apprendista nuovo, perché la copia sa già guardare una scheda, e le resta da
imparare soltanto a leggere lo schizzo. Su ogni ponte l'apprendista aggiunge i
suoi appunti a quelli del restauratore.

Su ogni ponte c'è una manopola che regola il volume degli appunti
dell'apprendista, e all'inizio tutte le manopole sono a zero: sono le
convoluzioni a zero. Un'altra manopola, anch'essa a zero, dosa lo schizzo che
entra nell'apprendista. [Il primo giorno, quindi, il restauratore lavora
esattamente come prima]{.pt-matita}, e niente di ciò che sa viene alterato da
un apprendista che dello schizzo non sa ancora nulla.

Al primo passo di addestramento si muovono soltanto le manopole dei ponti.
L'apprendista lavora già, perché è una copia, e i suoi appunti hanno senso; le
manopole a zero, però, li fermano sul ponte, e il restauratore non li riceve.
Per ora quegli appunti ripetono in buona parte ciò che il restauratore sa già,
e lasciarli passare non basterebbe a ottenere il quadro giusto. Bastano però a
dare all'addestramento una direzione da cui cominciare. L'addestramento
confronta il quadro ottenuto con quello che si voleva ottenere e, per ogni
manopola, vede da che parte girarla perché il quadro si avvicini a quello
voluto; poi la gira di poco. Se l'apprendista non avesse niente da dire, girare
la manopola non cambierebbe nulla, e l'addestramento non saprebbe in quale
verso girarla.

Con le manopole appena aperte, dal secondo passo l'apprendista si fa sentire,
e cominciano a imparare anche lui e la manopola dello schizzo. Se invece le
manopole partissero da posizioni casuali, il restauratore non si guasterebbe,
perché i suoi numeri non vengono toccati; i suoi quadri, però, uscirebbero
sporcati da appunti casuali, e anche le correzioni arriverebbero
all'apprendista in modo casuale, rovinando ciò che sapeva fare, cioè essere
una buona copia.

Siccome parte già sapendo guardare una scheda, all'apprendista bastano
relativamente pochi esempi: da qualche decina di migliaia di quadri con il
loro schizzo in su, contro le centinaia di milioni di immagini da cui ha
imparato il restauratore. Ci si aspetterebbe che migliorasse a poco a poco;
invece, raccontano gli autori, per qualche migliaio di passi sembra non
servire a niente, e poi all'improvviso il restauratore comincia a seguire lo
schizzo. Gli autori non spiegano perché il cambiamento sia così improvviso. I
quadri, intanto, restano buoni dall'inizio alla fine, perché il restauratore
non cambia mai, e togliendo l'apprendista lo si riavrebbe com'era.

In metà dei passi la commissione viene tolta e resta solo lo schizzo: in
questo modo l'apprendista è costretto a leggerlo, invece di lasciare che il
restauratore ricavi tutto dalla frase. Più apprendisti, uno per la posa e uno
per la profondità, possono lavorare insieme, e ciascuno somma i propri
appunti sugli stessi ponti.

Il metodo ha però un limite: l'apprendista aggiunge soltanto appunti, e la
seconda fase resta interamente al restauratore. L'apprendista gli indica dove
e con quale forma mettere ciò che sa già fare, mentre per insegnargli uno
stile nuovo si usa di solito LoRA. Se poi schizzo e commissione non si
accordano, ne esce un compromesso: negli esempi degli autori, lo schizzo di
una casa con la commissione «una torta squisita» produce torte a forma di
casa.

`````

`````{tab} Superiore

Sia $\mathcal{F}(\cdot\,;\Theta)$ un blocco della rete pre-addestrata, con
parametri $\Theta$ congelati, e sia $\mathcal{F}(\cdot\,;\Theta_c)$ una sua
copia, con parametri $\Theta_c$ inizializzati a $\Theta$. Una convoluzione a
zero $\mathcal{Z}(\cdot\,;\Theta_z)$ è una convoluzione $1\times1$ con pesi e
bias posti a zero. Indicati con $\mathbf{x}$ l'ingresso del blocco e con
$\mathbf{c}_f$ il controllo, già portato alla forma di $\mathbf{x}$ perché la
somma lo richiede, l'uscita del blocco controllato è

$$
\mathbf{y}_c = \mathcal{F}(\mathbf{x};\Theta)
+ \mathcal{Z}\Big(\mathcal{F}\big(\mathbf{x} + \mathcal{Z}(\mathbf{c}_f;\Theta_{z1});\,\Theta_c\big);\,\Theta_{z2}\Big),
$$

e all'inizializzazione vale $\mathbf{y}_c = \mathcal{F}(\mathbf{x};\Theta)$:
[il modello parte esattamente dal comportamento pre-addestrato]{.pt-matita}.
Nei primi passi la copia non riceve gradienti rumorosi che ne guasterebbero i
pesi, e il congelamento di $\Theta$ protegge l'originale dall'oblio e dal
sovradattamento ai pochi esempi nuovi. L'ablazione degli autori mostra che
l'inizializzazione a zero è necessaria: con convoluzioni di
collegamento inizializzate a caso la qualità scende al livello di
ControlNet-lite, una variante che al posto della copia ha un solo strato
convoluzionale per blocco; in altri termini, la copia perde le conoscenze di
partenza.

L'inizializzazione a zero, tuttavia, non blocca l'apprendimento. In ogni
posizione $p$ della griglia la convoluzione d'uscita è una mappa lineare sui
canali, $\mathbf{v}_p = \mathbf{W}_z\mathbf{u}_p + \mathbf{b}_z$, con
$\Theta_{z2} = (\mathbf{W}_z, \mathbf{b}_z)$ e $\mathbf{u}_p$ l'uscita della
copia, e quindi

$$
\frac{\partial\mathcal{L}}{\partial\mathbf{W}_z}
= \sum_p \frac{\partial\mathcal{L}}{\partial\mathbf{v}_p}\,\mathbf{u}_p^\top ,
$$

dove la somma corre su tutte le posizioni (e su tutti gli esempi). Questo
gradiente è in generale diverso da zero, perché $\mathbf{u}_p$ non è nulla.
Invece $\partial\mathbf{v}_p/\partial\mathbf{u}_p = \mathbf{W}_z = \mathbf{0}$,
e quindi al primo passo la copia e la convoluzione a zero d'ingresso hanno
gradiente nullo. Dopo il primo aggiornamento $\mathbf{W}_z \neq \mathbf{0}$, e
il gradiente raggiunge anche loro.

In Stable Diffusion si copiano i 12 blocchi del codificatore della U-Net e il
blocco centrale; le uscite della copia, passate attraverso convoluzioni a
zero, si sommano alle 12 connessioni di salto e all'uscita del blocco
centrale della U-Net congelata. Il controllo, un'immagine a piena
risoluzione, viene portato alla forma del latente da una piccola rete
convoluzionale, la cui uscita è il $\mathbf{c}_f$ dell'equazione. Poiché si
trova prima della convoluzione a zero d'ingresso, questa rete riceve
gradiente solo a partire dal terzo passo.

L'obiettivo è la stessa perdita di denoising, condizionata a testo e
controllo, $\mathbb{E}\,\|\boldsymbol{\epsilon} -
\boldsymbol{\epsilon}_\theta(\mathbf{z}_t, t, \tau(c), \mathbf{c}_f)\|^2$,
dove $\tau(c)$ sono gli embedding del prompt come nella perdita di LDM. La
perdita si minimizza rispetto ai soli parametri nuovi, cioè $\Theta_c$,
$\Theta_{z1}$ e $\Theta_{z2}$ di ogni blocco e quelli della piccola rete,
mentre i $\theta$ della U-Net restano fermi. Metà delle richieste è
sostituita a caso dalla stringa vuota, perché la rete impari a ricavare il
contenuto dal solo controllo. È un meccanismo diverso dal prompt vuoto una
volta su dieci con cui il modello di partenza impara la guida senza
classificatore: qui lo scopo è costringere la copia a leggere il controllo.

Gli autori osservano una *convergenza improvvisa*, senza darne una spiegazione:
la rete non impara il controllo a poco a poco, ma comincia a seguirlo
all'improvviso, di solito in meno di diecimila passi. Per tutto
l'addestramento, intanto, le immagini restano di buona qualità, grazie alle
convoluzioni a zero. L'addestramento è stabile sia con meno di cinquantamila
coppie sia con più di un milione (non collassa nemmeno con mille, e migliora
all'aumentare dei dati), perché la copia parte da pesi che sanno già leggere
un'immagine. Su una A100, per ogni passo di addestramento, gli autori misurano
circa il 23% di memoria e il 34% di tempo in più rispetto all'addestramento di
Stable Diffusion senza ControlNet. Più controlli si combinano sommando i
rispettivi residui, senza coefficienti di miscela.

Il meccanismo è lo stesso di {doc}`LoRA </Transformers/post-training>`, dove
$\mathbf{B} = \mathbf{0}$ all'inizio e quindi $\Delta\mathbf{W} = \mathbf{0}$:
appena aggiunto il ramo nuovo, il modello coincide esattamente con l'originale.
Anche la propagazione del gradiente segue lo stesso ordine: al primo passo
riceve gradiente solo $\mathbf{B}$, perché quello di $\mathbf{A}$ passa per
$\mathbf{B}^\top = \mathbf{0}$, così come qui lo riceve soltanto la
convoluzione d'uscita.

ControlNet ha però un limite di progetto: il controllo entra solo come somma
alle connessioni di salto e al blocco centrale, mentre il decodificatore della
U-Net, il text encoder e il VAE restano quelli del modello congelato. Il
metodo serve a disporre nello spazio ciò che il modello sa già generare, e
per uno stile o un soggetto nuovi si ricorre di solito a LoRA; il lavoro
originale non misura fin dove la copia possa spingersi oltre. Può anche
accadere che testo e controllo chiedano cose incompatibili: con lo schizzo di
una casa e il prompt «delicious cake», negli esempi degli autori escono torte
a forma di casa, che prendono la forma dal controllo e il contenuto dal
testo.

`````

Tre proprietà del metodo si possono verificare in piccolo con un blocco
convoluzionale «originale» congelato, la sua copia e le due convoluzioni a
zero. Al primo passo l'uscita coincide con quella dell'originale; solo la
convoluzione a zero d'uscita riceve un segnale per correggersi, cioè il
gradiente; dopo l'addestramento, infine, il controllo ha imparato la regola,
anche su esempi che non ha mai visto, senza che sia cambiato nessun peso
dell'originale.

```python
import copy
import torch
from torch import nn

torch.manual_seed(0)

# il blocco del modello già addestrato: resta fermo
originale = nn.Sequential(nn.Conv2d(4, 16, 3, padding=1), nn.SiLU(),
                          nn.Conv2d(16, 16, 3, padding=1))
originale.requires_grad_(False)

# la copia allenabile, che parte dagli stessi pesi, e le due convoluzioni a zero
copia = copy.deepcopy(originale).requires_grad_(True)
zero_in, zero_out = nn.Conv2d(4, 4, 1), nn.Conv2d(16, 16, 1)
for z in (zero_in, zero_out):
    nn.init.zeros_(z.weight)
    nn.init.zeros_(z.bias)

def controllato(x, c_f):
    return originale(x) + zero_out(copia(x + zero_in(c_f)))

x = torch.randn(8, 4, 16, 16)                  # il latente rumoroso
c_f = torch.randn(8, 4, 16, 16)                # il controllo (schizzo, posa)
guida = nn.Conv2d(4, 16, 3, padding=1)         # la regola che il controllo deve insegnare
with torch.no_grad():
    bersaglio = originale(x) + guida(c_f)

print("al primo passo l'uscita è quella dell'originale:",
      torch.equal(controllato(x, c_f), originale(x)))
perdita = (controllato(x, c_f) - bersaglio).pow(2).mean()
perdita.backward()
for nome, modulo in [("convoluzione a zero in uscita", zero_out),
                     ("copia allenabile", copia),
                     ("convoluzione a zero in ingresso", zero_in)]:
    g = sum(p.grad.abs().sum() for p in modulo.parameters())
    print(f"gradiente sulla {nome:32}: {'diverso da zero' if g > 0 else 'zero'}")

allenabili = [*copia.parameters(), *zero_in.parameters(), *zero_out.parameters()]
ottimizzatore = torch.optim.Adam(allenabili, lr=1e-2)
iniziale, prima = perdita.item(), [p.clone() for p in originale.parameters()]
for passo in range(500):
    ottimizzatore.zero_grad()
    perdita = (controllato(x, c_f) - bersaglio).pow(2).mean()
    perdita.backward()
    ottimizzatore.step()
print("dopo 500 passi la perdita è sotto un decimo di quella iniziale:",
      perdita.item() < iniziale / 10)
print("l'originale è rimasto identico:",
      all(torch.equal(a, b) for a, b in zip(prima, originale.parameters())))

with torch.no_grad():                          # esempi mai visti
    x_nuovo, c_nuovo = torch.randn(64, 4, 16, 16), torch.randn(64, 4, 16, 16)
    atteso = originale(x_nuovo) + guida(c_nuovo)
    errore = (controllato(x_nuovo, c_nuovo) - atteso).pow(2).mean()
    senza = guida(c_nuovo).pow(2).mean()       # l'errore del solo originale
print("su esempi nuovi l'errore è sotto un decimo di quello senza controllo:",
      bool(errore < senza / 10))
```

```text
al primo passo l'uscita è quella dell'originale: True
gradiente sulla convoluzione a zero in uscita   : diverso da zero
gradiente sulla copia allenabile                : zero
gradiente sulla convoluzione a zero in ingresso : zero
dopo 500 passi la perdita è sotto un decimo di quella iniziale: True
l'originale è rimasto identico: True
su esempi nuovi l'errore è sotto un decimo di quello senza controllo: True
```

## Le domande che restano aperte

Il {doc}`capitolo sui Transformer </Transformers/overview>` si chiudeva
elencando, senza attenuarli, i problemi aperti dei modelli di linguaggio. Anche
per la generazione di immagini restano aperti tre problemi, paralleli a quelli
e altrettanto strutturali.

Il primo problema riguarda il consenso. La stessa pipeline che dipinge un
gatto in acquerello può dipingere il volto di una persona reale in una scena
mai avvenuta, e con i pesi aperti è facile rimuovere le contromisure decise
da chi distribuisce il modello, come i filtri o le parole vietate nella
richiesta.

Il secondo problema riguarda i dati. Stable Diffusion è addestrato su
**LAION**, un enorme elenco pubblico di indirizzi di immagini raccolte dal web
insieme alla loro didascalia: miliardi di voci, prese senza distinzione di
provenienza. Fra queste ci sono anche opere protette dal diritto d'autore e
fotografie di persone che non hanno mai dato il proprio consenso. Su questo
punto si è aperto un vero contenzioso giudiziario: all'inizio del 2023 Getty
Images ha citato in giudizio Stability AI, e un gruppo di artisti ha fatto
causa a Stability AI, Midjourney e DeviantArt. A qualche anno dalle prime
cause le sentenze sono parziali e diverse da un paese all'altro, e la domanda
di fondo, cioè se addestrare un modello su opere protette sia lecito, non ha
ancora una risposta stabile.

Il terzo problema riguarda la provenienza, cioè la possibilità di stabilire
se un'immagine è stata generata oppure no. Il codice di rilascio di Stable
Diffusion inseriva di serie nelle immagini prodotte una filigrana invisibile,
cioè un segnale nascosto nei pixel che un programma sa riconoscere. Esistono
anche standard, come le *Content Credentials* del consorzio C2PA, che cercano
di certificare l'origine dei contenuti. Chi possiede i pesi, però, può
disattivare la filigrana con una riga di codice, e riconoscere l'origine di
un'immagine a posteriori resta una rincorsa. [Sono problemi aperti in senso
pieno: sono tecnici solo in parte, e la tecnica da sola non basta a
risolverli]{.pt-matita}.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Lavorare sui pixel è uno spreco, perché quasi tutti i 786.432 numeri di una
  fotografia descrivono la grana, non il gatto. L'idea di Stable Diffusion è
  spostare tutto il lavoro su una versione compressa della fotografia,
  quarantotto volte più piccola, e tornare ai pixel solo alla fine.
- A comprimere è l’archivista, che per ogni quadro scrive una scheda molto più
  piccola; a leggerla per ridipingere il quadro è il copista. I due si
  allenano insieme, e la scheda è buona se la copia somiglia all'originale.
  L'archivista, inoltre, scrive non un valore esatto ma un valore *con un
  margine*: così schede vicine diventano immagini simili, e attorno a ogni
  scheda c'è un'intera zona che il copista sa leggere. L'archivio, però, non è
  coperto tutto: prendendo una scheda a caso si finisce anche dove nessuna
  scheda è mai arrivata, e per questo a decidere su quale scheda fermarsi è il
  restauratore, non l'estrazione a caso.
- Il dettaglio che l'archivista non annota è perso per sempre: la scheda fissa
  il limite massimo della qualità finale, e nessuna bravura di chi lavora dopo
  può superarlo. È una delle ragioni per cui i primi modelli di questa
  famiglia sbagliavano scritte, volti piccoli e mani, tutti elementi fatti di
  dettagli fini.
- Il procedimento ha quattro mosse: l'archivista comprime, il restauratore fa
  il suo solito lavoro sulle schede invece che sui quadri, consultando la
  commissione scritta dal cliente, e infine il copista ridipinge. L'archivista
  impara per primo, e poi smette di imparare.
- Per decidere quanto seguire la richiesta si interroga la rete due volte,
  una volta senza la richiesta e una con la richiesta, e si misura di
  quanto le due risposte differiscono: quella differenza, piccola, è il
  contributo del testo. Si cammina poi nella direzione della prima risposta
  più quella differenza moltiplicata, di solito per sette e mezzo. Più grande
  è il fattore, più il modello ubbidisce e meno inventa; esagerando,
  l'immagine viene «sovracotta».
- I pesi aperti hanno fatto nascere una comunità, e non solo un insieme di
  utenti: sono nate tecniche per specializzare il modello con file da pochi
  megabyte, o per fargli seguire uno schizzo. Per lo schizzo si affianca al
  restauratore, che non si vuole toccare, un apprendista: è una copia della
  sua prima fase, guarda anche lo schizzo ed è collegato attraverso manopole
  che partono da zero. All'inizio il restauratore lavora come prima, e le
  manopole cominciano ad aprirsi già dal primo passo di addestramento. Se
  schizzo e commissione non si accordano, ne esce un compromesso.
- Restano aperti i problemi del consenso di chi viene ritratto, dei diritti
  sulle immagini con cui questi modelli sono addestrati e della provenienza,
  cioè della possibilità di stabilire se un'immagine è stata generata. Sono
  problemi strutturali quanto i difetti dei modelli di linguaggio, e la
  tecnica da sola non basta a risolverli.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- La diffusione sui pixel è dispendiosa, perché gran parte dei $786\,432$
  numeri di un'immagine $512 \times 512$ è dettaglio percettivo. I *latent
  diffusion models* {cite}`rombach2022high` spostano la diffusione in uno
  spazio compresso ($64 \times 64 \times 4$, cioè 48 volte meno valori).
- La compressione è affidata al variational autoencoder
  {cite}`kingma2014auto`: un encoder $q_\phi(\mathbf{z} \mid \mathbf{x})$ e un
  decoder $p_\psi(\mathbf{x} \mid \mathbf{z})$ addestrati sull'ELBO, il cui
  termine KL tiene aperto il margine e raccoglie i codici attorno al prior. In
  Stable Diffusion quel termine ha un peso minimo, e si aggiungono una perdita
  percettiva e una avversaria. Il VAE è addestrato prima e poi congelato, e la
  sua capacità di ricostruzione è un limite superiore alla qualità del
  sistema.
- Il latente va riscalato prima della diffusione (in SD 1.x con la costante
  $0{,}18215$), e la riscalatura va annullata prima della decodifica, perché
  lo schedule *variance-preserving* presuppone una varianza unitaria che il
  latente del VAE non ha.
- L'architettura è una catena encoder → diffusione con U-Net nel latente →
  decoder. Il prompt, trasformato dal text encoder di CLIP
  {cite}`radford2021learning`, entra nella U-Net attraverso la
  cross-attention, con la stessa formula dei Transformer: $\mathbf{Q}$ viene
  dal latente, $\mathbf{K}$ e $\mathbf{V}$ dal testo.
- La classifier-free guidance {cite}`ho2022classifier` addestra il modello
  anche senza prompt e in inferenza estrapola fra la predizione condizionata e
  quella non condizionata, con peso $w$: al crescere del peso aumenta
  l'aderenza al testo e diminuisce la varietà. Il «classificatore implicito» è
  un'ispirazione e non un oggetto, perché il campo guidato non è
  conservativo; per $w > 1$, inoltre, non si campiona più da
  $p(\mathbf{x} \mid c)$, e nemmeno dall'inclinata
  $p(\mathbf{x})\,p(c \mid \mathbf{x})^w$ della giustificazione corrente
  {cite}`bradley2024classifier`. I *negative prompt* sono la stessa formula
  con $c_{\mathrm{neg}}$ al posto di $\varnothing$.
- I pesi aperti (agosto 2022) hanno dato origine a un ecosistema (LoRA
  {cite}`hu2022lora`, ControlNet {cite}`zhang2023adding`, interfacce
  sviluppate dalla comunità) e a un'evoluzione dell'architettura che si
  conclude con la sostituzione della U-Net con un Transformer, nei Diffusion
  Transformer.
- ControlNet aggiunge una copia allenabile del codificatore della U-Net,
  collegata con convoluzioni $1\times1$ inizializzate a zero; con
  un'inizializzazione casuale la copia perderebbe ciò che sapeva. All'inizio
  $\mathbf{y}_c = \mathcal{F}(\mathbf{x};\Theta)$, al primo passo riceve
  gradiente solo la convoluzione a zero d'uscita, e i pesi originali non
  cambiano mai: è lo stesso meccanismo di LoRA, con $\mathbf{B} = \mathbf{0}$.
- Restano aperti i problemi del consenso, dei diritti sui dati di
  addestramento e della provenienza delle immagini, paralleli ai bias e alle
  allucinazioni dei modelli di linguaggio e altrettanto strutturali.
```

`````

Resta da vedere che cosa accade quando al posto della U-Net si mette il
Transformer dei modelli di linguaggio, come fanno i {doc}`Diffusion
Transformer </ModelliDiffusione/diffusion-transformer>`. Dell'architettura di
Stable Diffusion restano il VAE che comprime e il peso della guida, mentre la
cross-attention diventa uno dei modi di condizionare la rete messi a
confronto.
